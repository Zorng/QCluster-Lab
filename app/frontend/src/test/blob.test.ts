// The jsdom test environment can read blobs, as the download tests need (see setup.ts).
import { FixtureApiClient } from "../api/fixtureClient";

it("reads exported files as text in jsdom", async () => {
  expect(await new Blob(["a,b\r\n1,2\r\n"]).text()).toBe("a,b\r\n1,2\r\n");
  const api = new FixtureApiClient({ delayMs: 0 });
  const [first] = await api.listRuns();
  const record = JSON.parse(await (await api.exportFile(first.run_id, "record.json")).text());
  expect(record.run_id).toBe(first.run_id);
  const png = await api.getStudyArtifact("pca_clustering", "study-120730cca33741c6902fc98e98e7f9ab", "paired_quality.png");
  expect(new Uint8Array(await png.arrayBuffer()).slice(0, 4)).toEqual(new Uint8Array([0x89, 0x50, 0x4e, 0x47]));
});
