{
  description = "Dev shell for pesto-bench";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  inputs.flake-utils.url = "github:numtide/flake-utils";

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        llvm = pkgs.llvmPackages;
        python = pkgs.python3.withPackages (ps: with ps; [
          matplotlib
          pandas
          seaborn
        ]);
      in
      {
        devShells.default = pkgs.mkShell {
          packages = with pkgs; [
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

            # build Pluto (autotools + LLVM/clang)
            autoconf
            automake
            libtool
            flex
            bison
            texinfo
            llvm.llvm
            llvm.clang
            llvm.libclang
            llvm.openmp
            zlib
            ncurses
            libxml2
          ] ++ pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux [
            likwid
          ];

          shellHook = ''
            export CC=gcc
          '';
        };
      });
}
