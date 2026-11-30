#!/usr/bin/env bash
# Download SAM-3D Objects (gated, run `hf auth login` first) and the 4DAnything weights into checkpoints/.
set -eo pipefail
cd "$(dirname "$0")/.."
REPO=${A4D_HF_REPO:-ncc2/4DAnything}

if [ ! -f checkpoints/sam3d/pipeline.yaml ]; then
  hf download facebook/sam-3d-objects --repo-type model --local-dir checkpoints/sam3d_download
  mv checkpoints/sam3d_download/checkpoints checkpoints/sam3d && rm -rf checkpoints/sam3d_download
fi
# object-scale workspace: same weights, scene scale off (used by inference)
if [ ! -f checkpoints/sam3d_objscale/pipeline.yaml ]; then
  mkdir -p checkpoints/sam3d_objscale
  for f in checkpoints/sam3d/*; do ln -f "$f" checkpoints/sam3d_objscale/ 2>/dev/null || cp "$f" checkpoints/sam3d_objscale/; done
  rm checkpoints/sam3d_objscale/pipeline.yaml
  sed 's/use_scene_scale: true/use_scene_scale: false/' checkpoints/sam3d/pipeline.yaml > checkpoints/sam3d_objscale/pipeline.yaml
  grep -q "use_scene_scale: false" checkpoints/sam3d_objscale/pipeline.yaml
fi

mkdir -p checkpoints/4danything
hf download "$REPO" ss.pt slat.pt decoder.pt --local-dir checkpoints/4danything
cd checkpoints/4danything && sha256sum -c <<'SHA'
42082083dc68dbc652914a9e5e2bece8b2bf3c59416dcfacfba2e3b3f0a62976  ss.pt
7ecf6b784d27e001401900d4a5e1daadcf659261c8630f3f1cd05729b40a59be  slat.pt
4b592c07da6318423d9e7d8a23fb19435f82a8eb937eb17261f340679e851ea7  decoder.pt
SHA
