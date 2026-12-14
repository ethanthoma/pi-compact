{
  description = "Instant Rust-core async background compaction for Pi";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-parts.url = "github:hercules-ci/flake-parts";
  };

  outputs =
    inputs@{ flake-parts, ... }:
    flake-parts.lib.mkFlake { inherit inputs; } {
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];

      perSystem =
        { pkgs, lib, ... }:
        let
          pi-compact = pkgs.rustPlatform.buildRustPackage {
            pname = "pi-compact";
            version = "0.1.0";
            src = lib.fileset.toSource {
              root = ./.;
              fileset = lib.fileset.unions [
                ./Cargo.toml
                ./Cargo.lock
                ./src
                ./public.bin
                ./index.js
              ];
            };
            cargoLock.outputHashes."toks-0.4.0" = "sha256-a+AmQ+RlZm6zNtXnjhLBkIiTeH4SZfVM2Cc2iTzpfYA=";
            cargoLock.lockFile = ./Cargo.lock;
            nativeBuildInputs = with pkgs; [
              cargo
              rustc
              rustfmt
              clippy
              nodejs
            ];
            preCheck = ''
              cargo fmt --check
              cargo clippy --locked --offline --all-targets -- -D warnings
              node --check index.js
            '';
            postInstall = ''
              mkdir -p "$out/share/pi-compact"
              cp index.js "$out/share/pi-compact/"
              substituteInPlace "$out/share/pi-compact/index.js"                 --replace-fail '@piCompact@' "$out"
            '';
            meta.mainProgram = "pi-compact";
          };
        in
        {
          packages.default = pi-compact;
          checks.default = pi-compact;
        };
    };
}
