import { StrictMode } from "react";
import { act, render } from "@testing-library/react";
import { usePolling } from "./usePolling";

function Poller({ poll, active }: { poll: () => Promise<boolean>; active: boolean }) {
  usePolling(poll, 100, active);
  return null;
}

describe("usePolling", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("stops once the poll reports that every run finished", async () => {
    let calls = 0;
    const poll = vi.fn(async () => ++calls >= 3);
    render(<Poller poll={poll} active />);
    for (let i = 0; i < 10; i++) await act(async () => { await vi.advanceTimersByTimeAsync(100); });
    expect(poll).toHaveBeenCalledTimes(3);
  });

  it("stops when the view is left", async () => {
    const poll = vi.fn(async () => false);
    const { unmount } = render(<Poller poll={poll} active />);
    await act(async () => { await vi.advanceTimersByTimeAsync(250); });
    const before = poll.mock.calls.length;
    unmount();
    await act(async () => { await vi.advanceTimersByTimeAsync(1000); });
    expect(poll.mock.calls.length).toBe(before);
  });

  it("keeps polling after a failed request instead of giving up", async () => {
    let calls = 0;
    const poll = vi.fn(async () => {
      calls += 1;
      if (calls === 1) throw new Error("network down");
      return calls >= 2;
    });
    render(<Poller poll={poll} active />);
    for (let i = 0; i < 5; i++) await act(async () => { await vi.advanceTimersByTimeAsync(100); });
    expect(poll).toHaveBeenCalledTimes(2);
  });

  it("does nothing while inactive", async () => {
    const poll = vi.fn(async () => false);
    render(<Poller poll={poll} active={false} />);
    await act(async () => { await vi.advanceTimersByTimeAsync(500); });
    expect(poll).not.toHaveBeenCalled();
  });
});


describe("usePolling under StrictMode", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("does not double the first poll when React remounts the effect", async () => {
    const poll = vi.fn(async () => true);
    render(<StrictMode><Poller poll={poll} active /></StrictMode>);
    await act(async () => { await vi.advanceTimersByTimeAsync(50); });
    expect(poll).toHaveBeenCalledTimes(1);
  });
});
