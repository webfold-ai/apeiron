# Only vendor sources. Charon must still invoke the exact compiler in proof/patches/PINS.
{ lock ? ../../proof/extract/Cargo.lock }:
let
  pkgs = import (builtins.fetchTarball {
    url = "https://releases.nixos.org/nixos/26.05/nixos-26.05.13627.c56a87d8e41c/nixexprs.tar.xz";
    sha256 = "sha256-4D+5oPvxkOa6tTCWXi4jwRfmWhDXGRSrX4+eOTItLh0=";
  }) {};
  crane = import (builtins.fetchTarball {
    url = "https://github.com/ipetkov/crane/archive/692f7e9ef2ece8125b466f66f2af532b3edaed0d.tar.gz";
    sha256 = "sha256-lWhBbBvC05/xwivKBBiM2YNizpmgqCgyOIzomvRuwxs=";
  }) { inherit pkgs; };
in crane.vendorCargoDeps { cargoLock = lock; }
