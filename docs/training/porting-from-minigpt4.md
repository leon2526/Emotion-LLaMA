# Porting Emotion-LLaMA from vanilla MiniGPT-4 + Llama-2

This note is a checklist for turning a clean MiniGPT-4 (plus Llama-2) into the Emotion-LLaMA pipeline. Follow the stages below to mirror the modifications shipped in this repository.

## 1) Wire in the new pretrain checkpoints
- Point the MiniGPT model config to a local Llama-2-7b-chat-hf folder and the MiniGPT-v2 base weights. The finetune launcher reads these two fields from `train_configs/Emotion-LLaMA_finetune.yaml` so MiniGPT-4 can reuse them directly.

## 2) Add the emotion-specific dataset and builders
- Implement an emotion dataset that pairs a video frame with pre-extracted features (FaceMAE/VideoMAE/HuBERT) and task-specific prompts. In this repo that logic lives in `minigpt4/datasets/datasets/first_face.py` and drives how prompts, labels, and multimodal tensors are returned.
- Register the dataset with MiniGPT’s registry so training can discover it. `minigpt4/datasets/builders/image_text_pair_builder.py` wires `FeatureFaceDataset` to the key `feature_face_caption`, mirroring how vanilla builders expose COCO/BLIP data.
- Provide a dataset config for paths and splits. `minigpt4/configs/datasets/firstface/featureface.yaml` declares the video root and the annotation file so the builder can load your local MER/MERR data.

## 3) Support multimodal emotion tasks in the model
- Extend the core MiniGPT model to ingest both image embeddings and the stacked feature tensors returned by the dataset. In `minigpt4/models/minigpt_base.py`, the `<VideoHere>` and `<FeatureHere>` placeholders are expanded into vision tokens and feature tokens so Llama-2 sees the combined context.
- Add a lightweight attention head and cross-entropy objective for emotion labels (alongside the autoregressive language loss). `MiniGPTBase` builds an `Attention` module and `CrossEntropyLoss` so the model can output `emos_pred` for classification while still training generatively.

## 4) Keep the training loop but route to the new loss
- The standard MiniGPT training runner stays intact; only the task’s `train_step` needs to consume the emotion loss. `minigpt4/tasks/base_task.py` calls the model and returns `emos_loss`, so no bespoke loop code is required beyond pointing configs to the new dataset/model pieces.

## 5) Update inference/demo plumbing
- For interactive use, extend the conversation helper to extract video frames, run HuBERT for audio features, and insert both into the chat prompt. The `encode_img`/`upload_img` path in `minigpt4/conversation/conversation.py` demonstrates how to translate an uploaded video into the multimodal inputs expected by the model.

## Putting it together
Starting from vanilla MiniGPT-4, replicate the changes above: add the emotion dataset + builder + config, teach the base model to accept `<VideoHere>/<FeatureHere>` embeddings and emit an emotion head, switch the task to optimize `emos_loss`, and update the conversation helper for video/audio inputs. With Llama-2 and MiniGPT-v2 weights set in the finetune config, you will have the same training and demo flow as Emotion-LLaMA.
