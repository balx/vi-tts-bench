{
  description = "vi-tts-bench: uv and ffmpeg; each model has its own uv project under models/";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  outputs = { nixpkgs, ... }:
    let forAll = f: nixpkgs.lib.genAttrs [ "aarch64-darwin" "x86_64-linux" "aarch64-linux" ] (s: f nixpkgs.legacyPackages.${s});
    in {
      devShells = forAll (pkgs: {
        # UTMOSv2 fetches its weights with wget and git
        default = pkgs.mkShell { packages = [ pkgs.uv pkgs.ffmpeg pkgs.python3 pkgs.wget pkgs.git ]; };
      });
    };
}
