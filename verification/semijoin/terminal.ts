import { always } from "@antithesishq/bombadil";
import { actions, extract } from "@antithesishq/bombadil/terminal";
const line = extract(state => state.grid.rowText(0).trim());
export const validCounts = always(() => {
    const m = /^OK step=(\d+) keys=(\d+) probes=(\d+) hits=(\d+) members=(\d+)/.exec(line.current);
    // The driver answers with the counts it computed: a hit is a probe that is
    // a member, so the hits cannot exceed the probes, and the distinct members
    // cannot exceed the build entries.
    return !line.current.startsWith("FAIL")
        && (!m || (Number(m[4]) <= Number(m[3]) && Number(m[5]) <= Number(m[2])));
});
export const edits = actions(() => [
    { TypeText: { Regexp: "[0-7adsprxc]{1,12}\\r" } }
]);
