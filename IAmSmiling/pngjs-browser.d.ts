declare module 'pngjs/browser' {
  export const PNG: {
    sync: {
      read(data: Uint8Array | Buffer): {
        data: Uint8Array;
        height: number;
        width: number;
      };
    };
  };
}