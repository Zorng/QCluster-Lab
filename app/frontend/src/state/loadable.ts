/** Data that is loading, loaded, or failed with a message. */
export type Loadable<T> = { status: "idle" | "loading" } | { status: "ready"; data: T } | { status: "error"; message: string };
