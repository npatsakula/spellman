{
  description = "spellman — Cyrillic-optimized language detection (pure-Rust SIMD CPU inference & training)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

    flake-utils.url = "github:numtide/flake-utils";

    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    crane.url = "github:ipetkov/crane";
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      rust-overlay,
      crane,
    }:
    flake-utils.lib.eachSystem [ "x86_64-linux" ] (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          overlays = [ rust-overlay.overlays.default ];
        };

        rustStable = pkgs.rust-bin.stable.latest.default;

        craneLib = (crane.mkLib pkgs).overrideToolchain rustStable;

        src = pkgs.lib.cleanSourceWith {
          src = ./.;
          filter =
            path: type:
            (craneLib.filterCargoSources path type)
            # .cargo/config.toml carries the local build policy
            || (pkgs.lib.hasSuffix "/.cargo/config.toml" path)
            # tests/hash_vectors.rs reads the frozen v3 compatibility fixture
            || (pkgs.lib.hasSuffix ".json" path);
        };

        # Pure-Rust TLS (rustls via ureq) needs no system OpenSSL; keep
        # pkg-config only for any optional native libraries in dev shells.
        nativeBuildInputs = with pkgs; [
          pkg-config
        ];

        commonArgs = {
          inherit src nativeBuildInputs;
          # Store paths are shared through the binary cache, so override
          # .cargo/config.toml's `target-cpu=native`: fearless_simd dispatches
          # to AVX-512 / AVX2 / SSE2 at runtime on x86_64.
          RUSTFLAGS = "";
        };

        cargoArtifacts = craneLib.buildDepsOnly commonArgs;
      in
      {
        packages = rec {
          spellman = craneLib.buildPackage (
            commonArgs
            // {
              inherit cargoArtifacts;
              # the root manifest is virtual; give the store path a real name
              pname = "spellman";
              version = "0.4.0";
              meta.mainProgram = "spellman";
            }
          );
          default = spellman;
        };

        apps.default = {
          type = "app";
          program = pkgs.lib.getExe self.packages.${system}.spellman;
        };

        checks = {
          rustfmt = craneLib.cargoFmt { inherit src; };

          clippy = craneLib.cargoClippy (
            commonArgs
            // {
              inherit cargoArtifacts;
              cargoClippyExtraArgs = "--all-targets -- --deny warnings";
            }
          );

          test = craneLib.cargoNextest (
            commonArgs
            // {
              inherit cargoArtifacts;
            }
          );
        };

        # commonArgs already puts pkg-config/openssl.dev on the shell's PATH
        # via nativeBuildInputs.
        devShells.default = pkgs.mkShell (
          commonArgs
          // {
            packages = [
              rustStable
              pkgs.rust-analyzer
            ];
          }
        );
      }
    );
}
