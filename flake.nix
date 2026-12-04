{
  description = "Dev shell for pesto-bench";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  inputs.flake-utils.url = "github:numtide/flake-utils";
  # Pluto 0.13.0's bundled pet only builds against older clang APIs; LLVM 15
  # is gone from nixos-unstable, so take it from a release that still has it.
  inputs.nixpkgs-llvm15.url = "github:NixOS/nixpkgs/nixos-24.05";

  outputs =
    {
      self,
      nixpkgs,
      nixpkgs-llvm15,
      flake-utils,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        llvm = pkgs.llvmPackages;
        llvm15 = nixpkgs-llvm15.legacyPackages.${system}.llvmPackages_15;
        python = pkgs.python3.withPackages (
          ps: with ps; [
            matplotlib
            pandas
            seaborn
          ]
        );

        ntl = llvm.stdenv.mkDerivation rec {
          pname = "ntl";
          version = "11.5.1";
          src = pkgs.fetchurl {
            url = "https://www.shoup.net/ntl/ntl-${version}.tar.gz";
            sha256 = "sha256-IQ0GwxMGy8bq9oFEU8Vsd22djo3zbXTrMG9qUj0caoo=";
          };
          buildInputs = [
            pkgs.gmp
          ];
          nativeBuildInputs = [
            pkgs.perl # needed for ./configure
          ];
          sourceRoot = "${pname}-${version}/src";

          enableParallelBuilding = true;

          dontAddPrefix = true; # DEF_PREFIX instead
          configurePlatforms = [ ];
          configurePhase = ''
            ./configure PREFIX=$out NATIVE=off NTL_GMP_LIP=on CXX=${llvm.stdenv.cc.targetPrefix}c++
          '';
          doCheck = false;
        };
      in
      {
        devShells.default = pkgs.mkShell {
          packages =
            with pkgs;
            [
              # scripts/fetch_deps.sh
              bash
              git
              wget
              gnupatch
              gnutar
              gzip
              coreutils

              # benchmark tooling (tools/*.py)
              python

              # build Pesto
              cmake
              gnumake
              ninja
              pkg-config
              gcc
              gmp
              ntl

              # build Pluto (autotools + LLVM/clang)
              autoconf
              automake
              libtool
              flex
              bison
              texinfo
              llvm15.llvm
              llvm15.clang
              llvm15.libclang
              llvm15.openmp
              zlib
              ncurses
              libxml2
            ]
            ++ pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux [
              likwid
            ];

          shellHook = ''
            export CC=gcc
          '';
        };
      }
    );
}
