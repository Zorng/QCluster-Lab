import "@testing-library/jest-dom/vitest";

// jsdom has no object URLs; figures and downloads create them from Blobs.
if (!URL.createObjectURL) {
  Object.assign(URL, { createObjectURL: () => "blob:test", revokeObjectURL: () => undefined });
}
