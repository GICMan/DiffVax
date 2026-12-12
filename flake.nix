{
  description = "Machine Learning Project Env";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs?ref=nixos-unstable";
    nix-env.url = "git+ssh://git@github.com/GICMan/nix-env";
  };

  outputs =
    { nix-env, nixpkgs, ... }:
    let
      supportedSystems = [
        "x86_64-linux"
        "x86_64-darwin"
        "aarch64-linux"
        "aarch64-darwin"
      ];
      forAllSystems = nixpkgs.lib.genAttrs supportedSystems;
    in
    {
      devShells = forAllSystems (
        system:
        let
          pkgs = import nixpkgs {
            inherit system;
            config = {
              allowUnfree = true;
            };
          };
        in
        {
          default = nix-env.lib.mkDevShell {
            inherit system;
            inherit pkgs;

            name = "ml";

            packages = [
              pkgs.uv
              pkgs.pi-coding-agent
            ];

            grammars = grammars: [
              grammars.python
              grammars.toml
            ];

            lsps = {
              ruff = {
                cmd = [
                  "ruff"
                  "server"
                ];
                filetypes = [ "python" ];
                root_markers = [
                  "pyproject.toml"
                  "ruff.toml"
                  ".ruff.toml"
                  ".git"
                ];
              };
              basedpyright = {
                cmd = [
                  "basedpyright-langserver"
                  "--stdio"
                ];
                filetypes = [ "python" ];
                root_markers = [
                  "pyproject.toml"
                  ".git"
                ];
              };
            };
          };
        }
      );
    };
}
