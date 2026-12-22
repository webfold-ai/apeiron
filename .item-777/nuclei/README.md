# disclose.io nuclei enrichment template (adopted config)

`disclose-io-lookup.yaml` is `http/osint/disclose-io-lookup.yaml` from
`disclose/nuclei-templates` at `eb6d4c56d4077a08ee375cc00d5fd45e130f17f4` (2026-12-08), MIT,
copied byte-for-byte (sha256 `45b0299e2ff32726715d110b7f5d13ac84c6ec89ae4f2c9c220e60778bc888c8`);
`LICENSE.nuclei-templates` is the upstream licence text. It is data a nuclei runner reads, not
code: nothing here is compiled, vendored into a crate or linked.

What it does, read from the template: for each scanned host it sends
`POST https://lookup.disclose.io/api/lookup` with `{"input": "{{Host}}"}`, waits up to 45 s,
and emits one `info` finding when the answer's status is `complete` or `partial`, carrying the
organisation, the route summary and the ranked contact groups. It makes no request to the
scanned host and detects nothing on it. Every scanned host is sent to lookup.disclose.io, which
logs requests.

How it is referenced: by `-t <directory>` from the scanning config in
[`../scanner-wiring.md`](../scanner-wiring.md). Not installed into nuclei's default templates
directory, so no scan carries it unless it is named.
