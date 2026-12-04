// Walking the guided experiment pipeline in component tests.
import { screen } from "@testing-library/react";
import type userEvent from "@testing-library/user-event";

type User = ReturnType<typeof userEvent.setup>;

const CONTINUE = {
  preprocessing: "Continue to preprocessing",
  representation: "Continue to representation",
  clustering: "Continue to clustering",
  review: "Continue to review",
} as const;
const ORDER = ["preprocessing", "representation", "clustering", "review"] as const;
export type Target = (typeof ORDER)[number];

/** From the Data stage on a fresh app: wait for validation, then Continue until `target` is open. */
export async function toStage(user: User, target: Target) {
  await screen.findByText(/Validation passed/, {}, { timeout: 5000 });
  for (const stage of ORDER) {
    await user.click(await screen.findByRole("button", { name: CONTINUE[stage] }));
    if (stage === target) return;
  }
}

/** Continue from the current stage up to Review & run (stages already passed are skipped). */
export async function continueTo(user: User, target: Target) {
  const start = ORDER.findIndex((stage) => screen.queryByRole("button", { name: CONTINUE[stage] }));
  for (const stage of ORDER.slice(start)) {
    await user.click(screen.getByRole("button", { name: CONTINUE[stage] }));
    if (stage === target) return;
  }
}

export async function openHistory(user: User, tab: "Experiments" | "All saved runs" | "Saved studies") {
  await user.click(await screen.findByRole("button", { name: "Experiment history" }));
  await user.click(await screen.findByRole("tab", { name: tab }));
}
