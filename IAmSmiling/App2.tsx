import { Buffer } from 'buffer';
import React from 'react';
import {
  ActivityIndicator,
  Alert,
  Image,
  Pressable,
  SafeAreaView,
  ScrollView,
  StatusBar,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { decode as decodeJpeg } from 'jpeg-js';
import { PNG } from 'pngjs/browser';
import {
  Asset,
  ImageLibraryOptions,
  launchCamera,
  launchImageLibrary,
} from 'react-native-image-picker';
import DocumentPicker from 'react-native-document-picker';
import {
  Tensor,
  useTensorflowModel,
} from 'react-native-fast-tflite';

const modelAsset = require('./src/assets/models/smiling_detection_model.tflite');
const imagePickerOptions: ImageLibraryOptions = {
  assetRepresentationMode: 'compatible',
  includeBase64: true,
  mediaType: 'photo',
  presentationStyle: 'fullScreen',
  quality: 1,
  selectionLimit: 1,
};

type Classification = {
  confidence: number;
  isSmiling: boolean;
  rawOutput: number[];
};

type PreparedInput = {
  channels: number;
  height: number;
  input: ArrayBuffer;
  normalizationLabel: string;
  cropMethod: string;
  width: number;
};

function flattenValues(values: ArrayLike<number>): number[] {
  return Array.from(values as ArrayLike<number>, value => Number(value));
}

function toExactArrayBuffer(view: Uint8Array | Float32Array): ArrayBuffer {
  const out = new Uint8Array(view.byteLength);
  out.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
  return out.buffer;
}

function getModelInputLayout(inputTensor: Tensor) {
  const { shape } = inputTensor;

  if (shape.length === 4) {
    if (shape[0] === 1 && (shape[3] === 1 || shape[3] === 3)) {
      return {
        channels: shape[3],
        height: shape[1],
        layout: 'nhwc' as const,
        width: shape[2],
      };
    }

    if (shape[0] === 1 && (shape[1] === 1 || shape[1] === 3)) {
      return {
        channels: shape[1],
        height: shape[2],
        layout: 'nchw' as const,
        width: shape[3],
      };
    }
  }

  if (shape.length === 3) {
    if (shape[2] === 1 || shape[2] === 3) {
      return {
        channels: shape[2],
        height: shape[0],
        layout: 'hwc' as const,
        width: shape[1],
      };
    }

    if (shape[0] === 1 || shape[0] === 3) {
      return {
        channels: shape[0],
        height: shape[1],
        layout: 'chw' as const,
        width: shape[2],
      };
    }
  }

  throw new Error(
    `Unsupported input tensor shape: ${shape.join(' x ') || 'unknown'}`,
  );
}

function isPngFile(mimeType: string, filename: string, bytes: Uint8Array): boolean {
  if (mimeType.includes('png') || filename.endsWith('.png')) {
    return true;
  }

  return (
    bytes.length >= 4 &&
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47
  );
}

async function readImageBytes(source: {
  base64?: string | null;
  filename?: string | null;
  mimeType?: string | null;
  uri?: string | null;
}) {
  const mimeType = source.mimeType?.toLowerCase() ?? '';
  const filename = source.filename?.toLowerCase() ?? '';

  if (source.base64 != null) {
    const bytes = Uint8Array.from(Buffer.from(source.base64, 'base64'));
    return { bytes, filename, mimeType };
  }

  if (source.uri == null) {
    throw new Error('No image data found.');
  }

  const response = await fetch(source.uri);
  if (!response.ok) {
    throw new Error(`Failed to read selected file (${response.status}).`);
  }

  const buffer = await response.arrayBuffer();
  const bytes = new Uint8Array(buffer);
  const responseMimeType = response.headers.get('content-type')?.toLowerCase() ?? mimeType;

  return {
    bytes,
    filename,
    mimeType: responseMimeType,
  };
}

async function decodePickedImage(source: {
  base64?: string | null;
  fileName?: string | null;
  type?: string | null;
  uri?: string | null;
}) {
  const { bytes, filename, mimeType } = await readImageBytes({
    base64: source.base64,
    filename: source.fileName,
    mimeType: source.type,
    uri: source.uri,
  });

  if (isPngFile(mimeType, filename, bytes)) {
    const png = PNG.sync.read(Buffer.from(bytes));
    return {
      data: png.data,
      height: png.height,
      width: png.width,
    };
  }

  const jpeg = decodeJpeg(Buffer.from(bytes), {
    formatAsRGBA: true,
    useTArray: true,
  });

  return {
    data: jpeg.data,
    height: jpeg.height,
    width: jpeg.width,
  };
}


function squareCropAroundFace(
  rgba: Uint8Array,
  sourceWidth: number,
  sourceHeight: number,
): { data: Uint8Array; width: number; height: number } {
  const side = Math.min(sourceWidth, sourceHeight);

  // Centre horizontally; shift 10 % toward the top for typical selfie framing
  const left = Math.floor((sourceWidth - side) / 2);
  const topBias = Math.floor(sourceHeight * 0.10);
  const top = Math.max(0, Math.min(Math.floor((sourceHeight - side) / 2) - topBias, sourceHeight - side));

  const cropped = new Uint8Array(side * side * 4);
  for (let y = 0; y < side; y += 1) {
    const srcRow = (top + y) * sourceWidth + left;
    const dstRow = y * side;
    cropped.set(rgba.subarray(srcRow * 4, (srcRow + side) * 4), dstRow * 4);
  }

  return { data: cropped, width: side, height: side };
}


function resizeRgbaBilinear(
  rgba: Uint8Array,
  sourceWidth: number,
  sourceHeight: number,
  targetWidth: number,
  targetHeight: number,
) {
  const resized = new Uint8Array(targetWidth * targetHeight * 4);

  for (let y = 0; y < targetHeight; y += 1) {
    // Half-pixel center alignment matches tf.image.resize default
    const srcY = Math.max(0, (y + 0.5) / targetHeight * sourceHeight - 0.5);
    const y0 = Math.min(Math.floor(srcY), sourceHeight - 1);
    const y1 = Math.min(y0 + 1, sourceHeight - 1);
    const yFrac = srcY - y0;

    for (let x = 0; x < targetWidth; x += 1) {
      const srcX = Math.max(0, (x + 0.5) / targetWidth * sourceWidth - 0.5);
      const x0 = Math.min(Math.floor(srcX), sourceWidth - 1);
      const x1 = Math.min(x0 + 1, sourceWidth - 1);
      const xFrac = srcX - x0;

      const targetOffset = (y * targetWidth + x) * 4;

      for (let c = 0; c < 4; c += 1) {
        const topLeft     = rgba[(y0 * sourceWidth + x0) * 4 + c];
        const topRight    = rgba[(y0 * sourceWidth + x1) * 4 + c];
        const bottomLeft  = rgba[(y1 * sourceWidth + x0) * 4 + c];
        const bottomRight = rgba[(y1 * sourceWidth + x1) * 4 + c];

        resized[targetOffset + c] = Math.round(
          topLeft     * (1 - xFrac) * (1 - yFrac) +
          topRight    *      xFrac  * (1 - yFrac) +
          bottomLeft  * (1 - xFrac) *      yFrac  +
          bottomRight *      xFrac  *      yFrac,
        );
      }
    }
  }

  return resized;
}

function createInputTensor(
  rgba: Uint8Array,
  width: number,
  height: number,
  inputTensor: Tensor,
  cropMethod: string,
): PreparedInput {
  const { channels, layout } = getModelInputLayout(inputTensor);
  const totalValues = width * height * channels;
  const useFloat = inputTensor.dataType === 'float32';

  const target = useFloat
    ? new Float32Array(totalValues)
    : new Uint8Array(totalValues);
  const normalizationLabel = useFloat ? 'float32 normalized to 0-1' : 'uint8';

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const rgbaOffset = (y * width + x) * 4;
      const red = rgba[rgbaOffset];
      const green = rgba[rgbaOffset + 1];
      const blue = rgba[rgbaOffset + 2];
      const grayscale = Math.round(red * 0.299 + green * 0.587 + blue * 0.114);

      for (let channel = 0; channel < channels; channel += 1) {
        const sourceValue =
          channels === 1
            ? grayscale
            : channel === 0
              ? red
              : channel === 1
                ? green
                : blue;
        const normalizedValue = useFloat ? sourceValue / 255 : sourceValue;

        let targetIndex = y * width * channels + x * channels + channel;

        if (layout === 'nchw' || layout === 'chw') {
          targetIndex = channel * width * height + y * width + x;
        }

        target[targetIndex] = normalizedValue;
      }
    }
  }

  return {
    channels,
    cropMethod,
    height,
    input: toExactArrayBuffer(target),
    normalizationLabel,
    width,
  };
}

function outputBufferToValues(output: ArrayBuffer, dataType?: string): number[] {
  switch (dataType) {
    case 'uint8':
      return flattenValues(new Uint8Array(output));
    case 'int8':
      return flattenValues(new Int8Array(output));
    case 'int16':
      return flattenValues(new Int16Array(output));
    case 'int32':
      return flattenValues(new Int32Array(output));
    case 'float32':
    default:
      return flattenValues(new Float32Array(output));
  }
}

function classifyOutput(output: ArrayBuffer, outputDataType?: string): Classification {
  const values = outputBufferToValues(output, outputDataType);

  if (values.length === 0) {
    throw new Error('Model returned an empty output tensor.');
  }

  if (values.length === 1) {
    const rawScore = values[0];
    // rawScore is already 0-1 from the sigmoid output layer
    const probability = rawScore >= 0 && rawScore <= 1 ? rawScore : 1 / (1 + Math.exp(-rawScore));
    const isSmiling = probability >= 0.40; // threshold matches training evaluation
    
    return {
      // Show confidence in the predicted class, not the raw sigmoid value.
      // e.g. probability=0.25 → not smiling with 75% confidence (not 25%).
      confidence: isSmiling ? probability : 1 - probability,
      isSmiling,
      rawOutput: values,
    };
  }

  const expValues = values.map(value => Math.exp(value));
  const expSum = expValues.reduce((sum, value) => sum + value, 0);
  const probabilities =
    expSum > 0
      ? expValues.map(value => value / expSum)
      : values.map(value => Math.max(value, 0));
  const smilingScore = probabilities[1] ?? probabilities[0];
  const notSmilingScore = probabilities[0] ?? 0;

  return {
    confidence: Math.max(smilingScore, notSmilingScore),
    isSmiling: smilingScore >= notSmilingScore,
    rawOutput: values,
  };
}

function getErrorMessage(error: unknown) {
  if (error instanceof Error) {
    return error.message;
  }

  return 'Unknown error';
}

function ActionButton({
  label,
  onPress,
  variant = 'primary',
}: {
  label: string;
  onPress: () => void;
  variant?: 'primary' | 'secondary';
}) {
  return (
    <Pressable
      onPress={onPress}
      style={({ pressed }) => [
        styles.actionButton,
        variant === 'secondary'
          ? styles.secondaryButton
          : styles.primaryButton,
        pressed ? styles.buttonPressed : null,
      ]}>
      <Text
        style={
          variant === 'secondary'
            ? styles.secondaryButtonLabel
            : styles.primaryButtonLabel
        }>
        {label}
      </Text>
    </Pressable>
  );
}

function App2(): React.JSX.Element {
  const modelState = useTensorflowModel(modelAsset, []);
  const [busy, setBusy] = React.useState(false);
  const [errorMessage, setErrorMessage] = React.useState<string | null>(null);
  const [imageUri, setImageUri] = React.useState<string | null>(null);
  const [classification, setClassification] =
    React.useState<Classification | null>(null);
  const [modelSummary, setModelSummary] = React.useState<string>('Loading model...');
  const [preprocessSummary, setPreprocessSummary] = React.useState<string>('');

  React.useEffect(() => {
    if (modelState.state === 'loaded') {
      const inputTensor = modelState.model.inputs[0];
      const outputTensor = modelState.model.outputs[0];
      setModelSummary(
        `Input ${inputTensor.dataType} [${inputTensor.shape.join(', ')}] -> Output ${outputTensor.dataType} [${outputTensor.shape.join(', ')}]`,
      );
      return;
    }

    if (modelState.state === 'error') {
      setModelSummary(`Failed to load model: ${modelState.error.message}`);
      return;
    }

    setModelSummary('Loading model...');
  }, [modelState]);

  const runModel = React.useCallback(
    async (asset: Asset) => {
      if (modelState.state !== 'loaded') {
        Alert.alert('Model not ready', 'The smile detection model is still loading.');
        return;
      }

      const imageSource = asset.uri ?? null;
      setBusy(true);
      setErrorMessage(null);
      setImageUri(imageSource);

      try {
        const inputTensor = modelState.model.inputs[0];
        const decoded = await decodePickedImage(asset);
        const layout = getModelInputLayout(inputTensor);


        const cropped = {
          ...squareCropAroundFace(decoded.data, decoded.width, decoded.height),
          method: 'App heuristic crop',
        };

        const resizedRgba = resizeRgbaBilinear(
          cropped.data,
          cropped.width,
          cropped.height,
          layout.width,
          layout.height,
        );
        const prepared = createInputTensor(
          resizedRgba,
          layout.width,
          layout.height,
          inputTensor,
          cropped.method,
        );
        const outputs = await modelState.model.run([prepared.input]);
        const result = classifyOutput(
          outputs[0],
          modelState.model.outputs[0]?.dataType,
        );

        console.log('Input tensor info:', {
          channels: prepared.channels,
          height: prepared.height,
          width: prepared.width,
          normalization: prepared.normalizationLabel,
          firstFewValues: new Float32Array(prepared.input).slice(0, 10)
        });

        setClassification(result);
        setPreprocessSummary(
          `${prepared.cropMethod}; ${prepared.width}x${prepared.height}, ${prepared.channels} channel(s), ${prepared.normalizationLabel}`,
        );
      } catch (error) {
        const message = getErrorMessage(error);
        setClassification(null);
        setPreprocessSummary('');
        setErrorMessage(message);
        Alert.alert('Classification failed', message);
      } finally {
        setBusy(false);
      }
    },
    [modelState],
  );

  const openCamera = React.useCallback(async () => {
    const response = await launchCamera({
      ...imagePickerOptions,
      cameraType: 'front',
      saveToPhotos: false,
    });

    if (response.didCancel) {
      return;
    }

    if (response.errorCode != null) {
      const message = response.errorMessage ?? response.errorCode;
      setErrorMessage(message);
      Alert.alert('Camera error', message);
      return;
    }

    const asset = response.assets?.[0];
    if (asset != null) {
      await runModel(asset);
    }
  }, [runModel]);

  const openLibrary = React.useCallback(async () => {
    const response = await launchImageLibrary(imagePickerOptions);

    if (response.didCancel) {
      return;
    }

    if (response.errorCode != null) {
      const message = response.errorMessage ?? response.errorCode;
      setErrorMessage(message);
      Alert.alert('Image picker error', message);
      return;
    }

    const asset = response.assets?.[0];
    if (asset != null) {
      await runModel(asset);
    }
  }, [runModel]);

  const openFilePicker = React.useCallback(async () => {
    try {
      const selectedFile = await DocumentPicker.pickSingle({
        copyTo: 'cachesDirectory',
        presentationStyle: 'fullScreen',
        type: [DocumentPicker.types.images],
      });

      const fileUri = selectedFile.fileCopyUri ?? selectedFile.uri;
      await runModel({
        fileName: selectedFile.name ?? undefined,
        type: selectedFile.type ?? undefined,
        uri: fileUri,
      });
    } catch (error) {
      if (DocumentPicker.isCancel(error)) {
        return;
      }

      const message = getErrorMessage(error);
      setErrorMessage(message);
      Alert.alert('File picker error', message);
    }
  }, [runModel]);

  const statusLabel =
    modelState.state === 'loaded'
      ? 'Model ready'
      : modelState.state === 'error'
        ? 'Model failed'
        : 'Model loading';

  const confidenceLabel = classification
    ? `${Math.round(classification.confidence * 100)}% confidence`
    : null;

  return (
    <SafeAreaView style={styles.safeArea}>
      <StatusBar barStyle="light-content" />
      <ScrollView contentContainerStyle={styles.content}>
        <View style={styles.heroCard}>
          <Text style={styles.eyebrow}>Smile detector</Text>
          <Text style={styles.title}>I Am Smiling</Text>
          <Text style={styles.subtitle}>
            Take a photo, pick from your library, or browse image files from Files app.
          </Text>
          <View style={styles.badge}>
            <Text style={styles.badgeText}>{statusLabel}</Text>
          </View>
          <Text style={styles.modelPath}>{modelSummary}</Text>
        </View>

        <View style={styles.panel}>
          <Text style={styles.panelTitle}>Choose An Image</Text>
          <View style={styles.actionRow}>
            <ActionButton label="Use Camera" onPress={openCamera} />
            <ActionButton
              label="Browse Image"
              onPress={openLibrary}
              variant="secondary"
            />
            <ActionButton
              label="Browse File"
              onPress={openFilePicker}
              variant="secondary"
            />
          </View>

          {busy ? (
            <View style={styles.busyRow}>
              <ActivityIndicator color="#56d0ff" />
              <Text style={styles.busyText}>Running smile detection...</Text>
            </View>
          ) : null}

          {imageUri != null ? (
            <Image source={{ uri: imageUri }} style={styles.previewImage} />
          ) : (
            <View style={styles.emptyPreview}>
              <Text style={styles.emptyPreviewText}>
                No image selected yet.
              </Text>
            </View>
          )}
        </View>

        <View style={styles.panel}>
          <Text style={styles.panelTitle}>Result</Text>
          {classification != null ? (
            <>
              <Text style={styles.resultHeadline}>
                {classification.isSmiling ? 'Smiling' : 'Not Smiling'}
              </Text>
              <Text style={styles.resultConfidence}>{confidenceLabel}</Text>
              <Text style={styles.resultMeta}>{preprocessSummary}</Text>
              {/* <Text style={styles.resultMeta}>
                Raw output: [{classification.rawOutput.join(', ')}]
              </Text> */}
            </>
          ) : (
            <Text style={styles.preparedItem}>
              Pick an image to run a binary smile classification.
            </Text>
          )}

          {errorMessage != null ? (
            <Text style={styles.errorText}>{errorMessage}</Text>
          ) : null}
        </View>

        {/* <View style={styles.panel}>
          <Text style={styles.panelTitle}>Assumptions</Text>
          <Text style={styles.preparedItem}>
            The app reads the first model input tensor and resizes the image to match it.
          </Text>
          <Text style={styles.preparedItem}>
            Float32 inputs are normalized to 0-1. Uint8 inputs are passed as 0-255.
          </Text>
          <Text style={styles.preparedItem}>
            Binary outputs are interpreted as either a single probability or two class scores.
          </Text>
        </View> */}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
    backgroundColor: '#08131f',
  },
  content: {
    padding: 20,
    gap: 18,
  },
  heroCard: {
    borderRadius: 28,
    padding: 24,
    backgroundColor: '#10263d',
    borderWidth: 1,
    borderColor: '#2d4f73',
  },
  eyebrow: {
    fontSize: 12,
    fontWeight: '700',
    letterSpacing: 2,
    textTransform: 'uppercase',
    color: '#89b4de',
    marginBottom: 10,
  },
  title: {
    fontSize: 36,
    fontWeight: '800',
    color: '#f5fbff',
    marginBottom: 12,
  },
  subtitle: {
    fontSize: 16,
    lineHeight: 24,
    color: '#c1d5e8',
    marginBottom: 18,
  },
  badge: {
    alignSelf: 'flex-start',
    backgroundColor: '#dff3ff',
    borderRadius: 999,
    paddingHorizontal: 12,
    paddingVertical: 6,
    marginBottom: 12,
  },
  badgeText: {
    color: '#0d3b66',
    fontSize: 12,
    fontWeight: '700',
    textTransform: 'uppercase',
    letterSpacing: 1,
  },
  modelPath: {
    fontSize: 15,
    lineHeight: 22,
    fontWeight: '600',
    color: '#8be9b7',
  },
  panel: {
    borderRadius: 24,
    padding: 20,
    backgroundColor: '#0c1d2f',
    borderWidth: 1,
    borderColor: '#1a3854',
  },
  panelTitle: {
    fontSize: 20,
    fontWeight: '800',
    color: '#f5fbff',
    marginBottom: 16,
  },
  actionRow: {
    gap: 12,
    marginBottom: 16,
  },
  actionButton: {
    borderRadius: 16,
    paddingHorizontal: 16,
    paddingVertical: 14,
  },
  primaryButton: {
    backgroundColor: '#56d0ff',
  },
  secondaryButton: {
    backgroundColor: '#14304b',
    borderWidth: 1,
    borderColor: '#2f5a82',
  },
  primaryButtonLabel: {
    color: '#05233d',
    fontSize: 16,
    fontWeight: '800',
    textAlign: 'center',
  },
  secondaryButtonLabel: {
    color: '#dff3ff',
    fontSize: 16,
    fontWeight: '700',
    textAlign: 'center',
  },
  buttonPressed: {
    opacity: 0.82,
  },
  busyRow: {
    alignItems: 'center',
    flexDirection: 'row',
    gap: 10,
    marginBottom: 16,
  },
  busyText: {
    color: '#cce2f4',
    fontSize: 15,
  },
  previewImage: {
    width: '100%',
    aspectRatio: 1,
    borderRadius: 18,
    backgroundColor: '#12273b',
  },
  emptyPreview: {
    alignItems: 'center',
    borderRadius: 18,
    borderWidth: 1,
    borderColor: '#274766',
    minHeight: 240,
    justifyContent: 'center',
    backgroundColor: '#102236',
  },
  emptyPreviewText: {
    color: '#90aeca',
    fontSize: 15,
  },
  preparedItem: {
    fontSize: 15,
    lineHeight: 22,
    color: '#d6e4f1',
    marginBottom: 8,
  },
  resultHeadline: {
    color: '#f5fbff',
    fontSize: 28,
    fontWeight: '800',
    marginBottom: 8,
  },
  resultConfidence: {
    color: '#81e2ae',
    fontSize: 18,
    fontWeight: '700',
    marginBottom: 8,
  },
  resultMeta: {
    color: '#c0d6ea',
    fontSize: 14,
    lineHeight: 21,
    marginBottom: 6,
  },
  errorText: {
    color: '#ff9f9f',
    fontSize: 14,
    lineHeight: 21,
    marginTop: 12,
  },
});

export default App2;
