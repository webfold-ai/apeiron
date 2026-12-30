import { always } from "@antithesishq/bombadil";
import { actions, extract } from "@antithesishq/bombadil/terminal";
const line = extract(state => state.grid.rowText(0).trim());
export const validCounts = always(() => {
    const m = /^OK step=(\d+) keys=(\d+) probes=(\d+) hits=(\d+)/.exec(line.current);
    return !line.current.startsWith("FAIL") && (!m || Number(m[4]) <= Number(m[3]));
});
export const edits = actions(() => [
    { TypeText: { Regexp: "[0-7adspr]{1,12}\\r" } }
]);
