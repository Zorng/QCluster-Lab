import "@testing-library/jest-dom/vitest";

// jsdom has no object URLs; figures and downloads create them from Blobs.
if (!URL.createObjectURL) {
  Object.assign(URL, { createObjectURL: () => "blob:test", revokeObjectURL: () => undefined });
}

// jsdom replaces Blob with its own, which lacks text() and arrayBuffer(); download tests read blobs
// (exports, study artifacts), so read them through jsdom's FileReader.
function readBlob<T>(blob: Blob, how: "readAsText" | "readAsArrayBuffer"): Promise<T> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as T);
    reader.onerror = () => reject(reader.error);
    reader[how](blob);
  });
}
if (typeof Blob !== "undefined" && !Blob.prototype.text) {
  Blob.prototype.text = function text(this: Blob) { return readBlob<string>(this, "readAsText"); };
}
if (typeof Blob !== "undefined" && !Blob.prototype.arrayBuffer) {
  Blob.prototype.arrayBuffer = function arrayBuffer(this: Blob) { return readBlob<ArrayBuffer>(this, "readAsArrayBuffer"); };
}

// IndexedDB (#76): an in-memory implementation, fresh for every test so stored experiments never leak.
import "fake-indexeddb/auto";
import { IDBFactory } from "fake-indexeddb";
beforeEach(() => { globalThis.indexedDB = new IDBFactory(); });
