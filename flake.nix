{
  description = "Development environment for routing-llm";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = false;
        };

        python = pkgs.python312;
        llamaCpp = pkgs.llama-cpp;
      in
      {
        devShells.default = pkgs.mkShell {
          packages =
            with pkgs;
            [
              python
              uv

              llamaCpp

              cmake
              git
              pkg-config
              ripgrep
            ]
            ++ lib.optionals stdenv.isDarwin [
              libiconv
            ];

          env = {
            UV_PYTHON = "${python}/bin/python";
            UV_PROJECT_ENVIRONMENT = ".venv";
            LLAMA_ARG_FLASH_ATTN = "auto";
            LLAMA_ARG_CACHE_TYPE_K = "q8_0";
            LLAMA_ARG_CACHE_TYPE_V = "q8_0";
            PYTHONUNBUFFERED = "1";
          };

          shellHook = ''
            echo "routing-llm dev shell"
            echo "python: $(${python}/bin/python --version)"
            echo "uv: $(uv --version)"
            echo "llama.cpp: $(llama-cli --version 2>&1 | head -n 1)"
            echo "llama.cpp defaults: flash-attn=$LLAMA_ARG_FLASH_ATTN cache-k=$LLAMA_ARG_CACHE_TYPE_K cache-v=$LLAMA_ARG_CACHE_TYPE_V"
            echo "attn-rot disable: ''${LLAMA_ATTN_ROT_DISABLE:-unset}"
          '';
        };
      }
    );
}
