# Scanner wiring: the disclose.io nuclei enrichment template in 0sec and strix

What is adopted: `disclose/nuclei-templates` at `eb6d4c56d4077a08ee375cc00d5fd45e130f17f4`
(MIT), one template, copied byte-for-byte to [`nuclei/disclose-io-lookup.yaml`](nuclei/disclose-io-lookup.yaml)
(sha256 `45b0299e2ff32726715d110b7f5d13ac84c6ec89ae4f2c9c220e60778bc888c8`) with the upstream
licence beside it. It is an **enrichment** template: for each scanned host it sends
`POST https://lookup.disclose.io/api/lookup` with `{"input": "{{Host}}"}` and emits one `info`
finding when the answer's status is `complete` or `partial`. It detects nothing on the target and
sends nothing to it. Nothing in this file was run this slice; every line below is read from the
template, from the two scanners' sources, or from upstream documentation, and says which.

## What the template needs from a runner

Read from the template source:

| need | why |
|---|---|
| protocol `http` allowed | the template is an `http` template (raw request to lookup.disclose.io) |
| tags `osint,disclosure,enrichment,disclose` not excluded | a runner that excludes any of them drops the template |
| no redirect following required | the API answers 200 directly |
| the template's own `User-Agent` and `X-Lookup-Client` kept | upstream README: requests with other scanner user agents may be refused with 403 |
| a per-request timeout of 45 s | the template sets `@timeout: 45s`; a runner cap below that drops slow answers (upstream: a lookup can take up to 45 s) |
| low parallelism for many hosts | upstream: `-bs 4 -rl 2`; the service answers 503 when busy and the finding is then simply missing |
| egress to `lookup.disclose.io` | every scanned host is sent to it and logged there (upstream README) — a target list under NDA must not be run through it |

## 0sec (`webfold-ai/0security`)

**Config file: none exists for templates.** `--templates <path>` is a per-run flag on
`0security scan` (`packages/cli/src/commands/scan.ts`, option text: "With --target-url: a Nuclei
template file or folder to run **instead of** the templates Nuclei has installed. 0 never
downloads templates"). It is passed through as nuclei's `-t <path>` by
`nucleiArguments()` in `packages/cli/src/nuclei-target.ts`. There is no settings key, no
`ZERO_NUCLEI_TEMPLATES` variable and no central-policy entry for it (searched:
`packages/cli/src/state/settings.ts`, `central-policy/schema.ts`). So the adoption is the command
line the CI recipe or wrapper issues, plus one directory on the runner.

### Install (once per runner; 0 never downloads templates, so the operator does)

```sh
mkdir -p ~/.0/nuclei-templates
git clone --depth 1 https://github.com/projectdiscovery/nuclei-templates.git \
  ~/.0/nuclei-templates/nuclei-templates          # the detection templates you already run
cp -r <this-lane>/.item-777/nuclei ~/.0/nuclei-templates/disclose
```

Nuclei walks a template directory recursively and reads `*.yaml`, so one root holding both
sub-trees runs both sets. The `LICENSE.nuclei-templates` file beside the template is not YAML
and is ignored.

### Diff: the invocation

`--templates` is **exclusive** (it replaces the installed set), so a detection scan that also
enriches points it at the merged root, not at the disclose directory alone:

```diff
- 0security scan --scanner nuclei --target-url "$TARGET_URL" --scope-file scope.txt
+ 0security scan --scanner nuclei --target-url "$TARGET_URL" --scope-file scope.txt \
+      --templates ~/.0/nuclei-templates
```

Equivalently the disclose directory alone (`--templates ~/.0/nuclei-templates/disclose`) runs
the enrichment and nothing else.

### What 0sec passes to nuclei, and how the template fares

`nucleiArguments()` (read from source): `-u <pinned url> -jle <out> -rl 10 -c 5 -etags
intrusive,dos,fuzz -ni -duc -silent -nc -retries 0 -timeout 10 -pt http -dr [-t <templates>]
[-H "Host: <name>" -sni <name>]`.

| flag | effect on this template |
|---|---|
| `-pt http` | keeps it (it is `http`) |
| `-etags intrusive,dos,fuzz` | keeps it (none of its tags) |
| `-timeout 10` | the template's `@timeout: 45s` overrides the default per request |
| `-ni`, `-duc`, `-dr`, `-nc`, `-silent` | no effect on it (`-ni` only disables interactsh) |
| `-c 5`, `-rl 10` | one host per 0sec run (one `--target-url`), so no 503 pressure |

**Caveat, pinned address.** 0sec resolves the target itself and hands nuclei the **address**:
`pinnedUrl()` rewrites `-u https://<address>/` and adds `-H "Host: <name>" -sni <name>` so
nuclei cannot resolve the name elsewhere. The template's `{{Host}}` is therefore the address
URL, and the lookup is attributed by network block (the hosting provider's or the organisation's
registered block), not by the program's domain. The finding is still correct as "who answers for
this address"; it is not the program's route. Two interactions are **unverified** here because
nothing was run: whether nuclei lets the template's own `Host: lookup.disclose.io` win over the
global `-H` header, and whether the global `-sni <target name>` breaks the TLS handshake with
lookup.disclose.io (a wrong SNI would make the finding silently absent). Program a check of
both into the first real run: the expected `info` finding with `extractor` results, or its
absence, is the evidence.

**For the program's route, resolve by name, outside the pinned run:** item 780's
disclosure-lookup CLI on the registered domain (`disclosure-lookup mozilla.org`), or the talon
seam over the hosts a captured scan touched (talon PR of this slice). Both read the domain.

## strix (`usestrix/strix`)

**Config file: none carries templates.** strix is an LLM agent that runs nuclei itself through
its terminal tool; its system prompt (`strix/agents/StrixAgent/system_prompt.jinja`, lines naming
`nuclei`) lists nuclei among the preferred batch-mode scanners and says "nuclei - Vulnerability
scanner with templates". `~/.strix/cli-config.json` holds LLM settings only, and skills load
solely from the package directory (`strix/skills/__init__.py`: `skills_dir =
Path(__file__).parent`); there is no user skill or agent directory in this version. So the
template directory is referenced by the `-t` the agent puts on the nuclei command line, and the
instruction to put it there comes from the operator's task prompt (or a fork patch, below).

### Install (once per machine where strix runs nuclei)

```sh
mkdir -p ~/.strix/nuclei-templates
cp -r <this-lane>/.item-777/nuclei ~/.strix/nuclei-templates/disclose
```

Kept out of nuclei's default templates directory (`$HOME/nuclei-templates`, which a bare
`nuclei -u …` runs in full) on purpose: installed there, every default scan, strix's included,
would silently send each scanned host to lookup.disclose.io. Off by default, on by `-t`.

### Diff: the instruction the agent is given

Added to the strix task prompt (the text the operator types; no file):

```diff
+ When you run nuclei, add: -t ~/.strix/nuclei-templates/disclose -bs 4 -rl 2
+ A finding with id disclose-io-lookup is the owner's reporting route, not a vulnerability;
+ cite its extracted contacts in the report and do not test outside the program's scope.
+ Do not use it on targets under NDA: it sends each host to lookup.disclose.io.
```

### Alternative: a fork patch to the system prompt (offered, not applied)

A three-line addition to `strix/agents/StrixAgent/system_prompt.jinja` next to the existing
nuclei lines (121, 332, 348) carrying the same instruction. That is a change to strix's source
and belongs to the strix fork's own review, not to this slice.

## What this wiring does not cover

- No run: neither invocation above was executed against any host this slice.
- The template reports one route class per lookup (its extractor list); it is not the
  disclosure-lookup CLI and has no offline mode.
- Caido and ZAP keep their own plugins (`caido-lookup`, `zap-lookup`, MIT) where they are
  already installed; this slice does not touch them.
