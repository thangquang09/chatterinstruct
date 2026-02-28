import logging

logger = logging.getLogger(__name__)


def count_params(module, name):
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    return trainable, total


def log_params(t3_model):
    logger.info("=" * 50)
    logger.info("TRAINABLE PARAMETERS BREAKDOWN:")
    logger.info("=" * 50)

    # T3 overall
    t3_trainable, t3_total = count_params(t3_model, "T3")
    logger.info(
        f"  T3 Total: {t3_trainable:,} / {t3_total:,} ({100 * t3_trainable / t3_total:.2f}%)"
    )

    # Breakdown by component
    if hasattr(t3_model, "tfmr"):
        tfmr_train, tfmr_total = count_params(t3_model.tfmr, "LlamaModel")
        logger.info(f"    - LlamaModel (tfmr): {tfmr_train:,} trainable")

        # AdaRMSNorm Adapters (inside each layer)
        ada_train_total = 0
        if hasattr(t3_model.tfmr, "layers"):
            for layer in t3_model.tfmr.layers:
                if hasattr(layer, "input_adapter"):
                    ada_train_total += sum(
                        p.numel()
                        for p in layer.input_adapter.parameters()
                        if p.requires_grad
                    )
                if hasattr(layer, "post_attention_adapter"):
                    ada_train_total += sum(
                        p.numel()
                        for p in layer.post_attention_adapter.parameters()
                        if p.requires_grad
                    )
        if ada_train_total > 0:
            num_layers = (
                len(t3_model.tfmr.layers) if hasattr(t3_model.tfmr, "layers") else 0
            )
            logger.info(
                f"    - AdaRMSNorm Adapters ({num_layers} layers × 2): {ada_train_total:,} trainable"
            )

    if hasattr(t3_model, "text_emb"):
        emb_train, _ = count_params(t3_model.text_emb, "text_emb")
        logger.info(f"    - Text Embedding: {emb_train:,} trainable")

    if hasattr(t3_model, "speech_emb"):
        emb_train, _ = count_params(t3_model.speech_emb, "speech_emb")
        logger.info(f"    - Speech Embedding: {emb_train:,} trainable")

    if hasattr(t3_model, "text_head"):
        head_train, _ = count_params(t3_model.text_head, "text_head")
        logger.info(f"    - Text Head: {head_train:,} trainable")

    if hasattr(t3_model, "speech_head"):
        head_train, _ = count_params(t3_model.speech_head, "speech_head")
        logger.info(f"    - Speech Head: {head_train:,} trainable")

    if hasattr(t3_model, "instr_encoder"):
        enc_train, enc_total = count_params(
            t3_model.instr_encoder, "InstructionEncoder"
        )
        logger.info(f"    - InstructionEncoder: {enc_train:,} trainable (should be 0)")

    logger.info("=" * 50)
