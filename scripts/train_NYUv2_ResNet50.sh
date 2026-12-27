export CUBLAS_WORKSPACE_CONFIG=:4096:8
source activate ~/anaconda3/envs/C2PFC

export Dataset=NYUv2

echo "start training"
echo "Training Dataset: $Dataset"
echo "Seed: 42"
echo "Using GPUs: $1"

python main.py cuda_visible_devices=[$1] training_dataset=$Dataset seed=42 training.epochs=100 training.save_epoch=10 \
  training.two_stage.stage1_epochs=50 training.two_stage.stage1_save_epoch=10 \
  model.backbone=resnet_50 model.decoder_type=fpn model.pretrained_backbone=resnet50.a1_in1k \
  "model.timm_img_size=[480, 640]" "training.window_size=[480, 640]"
