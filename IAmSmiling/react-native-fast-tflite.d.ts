declare module 'react-native-fast-tflite' {
  export type Tensor = {
    name: string;
    dataType: string;
    shape: number[];
  };

  export type TfliteModel = {
    delegates: string[];
    inputs: Tensor[];
    outputs: Tensor[];
    runSync(input: ArrayBuffer[]): ArrayBuffer[];
    run(input: ArrayBuffer[]): Promise<ArrayBuffer[]>;
  };

  export type TensorflowPlugin =
    | { state: 'loading'; model: undefined }
    | { state: 'loaded'; model: TfliteModel }
    | { state: 'error'; model: undefined; error: Error };

  export function useTensorflowModel(
    source: number | { url: string },
    delegates: string[]
  ): TensorflowPlugin;
}
