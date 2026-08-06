from collections.abc import Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionalEncoding2D(nn.Module):
    """Static 2D Sinusoidal Positional Encoding for HMER.

    Encodes vertical (row) and horizontal (col) dimensions directly without
    relying on learnable parameters, ensuring zero noisy initialization.
    """

    def __init__(self, d_model, height=8, width=50):
        super(SinusoidalPositionalEncoding2D, self).__init__()
        assert (
            d_model % 4 == 0
        ), "d_model must be a multiple of 4 for 2D Sinusoidal PE"
        self.d_model = d_model

        d_row = d_model // 2
        d_col = d_model // 2

        pe = torch.zeros(d_model, height, width)

        # 1. Build row (vertical) sinusoidal encodings
        position_y = torch.arange(0, height, dtype=torch.float).unsqueeze(
            1
        )  # [H, 1]
        div_term_y = torch.exp(
            torch.arange(0, d_row, 2, dtype=torch.float)
            * -(np.log(10000.0) / d_row)
        )  # [d_row // 2]
        pe_y_sin = torch.sin(position_y * div_term_y)  # [H, d_row // 2]
        pe_y_cos = torch.cos(position_y * div_term_y)  # [H, d_row // 2]

        for w_idx in range(width):
            pe[0:d_row:2, :, w_idx] = pe_y_sin.t()
            pe[1:d_row:2, :, w_idx] = pe_y_cos.t()

        # 2. Build column (horizontal) sinusoidal encodings
        position_x = torch.arange(0, width, dtype=torch.float).unsqueeze(
            1
        )  # [W, 1]
        div_term_x = torch.exp(
            torch.arange(0, d_col, 2, dtype=torch.float)
            * -(np.log(10000.0) / d_col)
        )  # [d_col // 2]
        pe_x_sin = torch.sin(position_x * div_term_x)  # [W, d_col // 2]
        pe_x_cos = torch.cos(position_x * div_term_x)  # [W, d_col // 2]

        for h_idx in range(height):
            pe[d_row : d_model : 2, h_idx, :] = pe_x_sin.t()
            pe[d_row + 1 : d_model : 2, h_idx, :] = pe_x_cos.t()

        self.register_buffer("pe", pe.unsqueeze(0))  # Shape: [1, Channel, H, W]

    def forward(self, x):
        h, w = x.size(2), x.size(3)
        return x + self.pe[:, :, :h, :w].to(x.device)


class ResNetBlock(nn.Module):
    """Residual Bottleneck Block to promote healthy gradient flow."""

    def __init__(self, in_channels, out_channels, stride=1):
        super(ResNetBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class CNNEncoder(nn.Module):
    """ResNet-based Encoder designed for 128x400 math images.

    Preserves structural height resolution (8 px) to avoid blending small
    symbols like decimals, commas, and inequalities.
    """

    def __init__(self, out_channels=512):
        super(CNNEncoder, self).__init__()

        self.conv_init = nn.Conv2d(
            1, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn_init = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # Downsample Block 1: 128x400 -> 64x200
        self.layer1 = ResNetBlock(64, 128, stride=2)
        # Downsample Block 2: 64x200 -> 32x100
        self.layer2 = ResNetBlock(128, 256, stride=2)
        # Downsample Block 3: 32x100 -> 16x50
        self.layer3 = ResNetBlock(256, 256, stride=2)
        # Downsample Block 4: 16x50 -> 8x50
        self.layer4 = nn.Sequential(
            nn.Conv2d(
                256,
                512,
                kernel_size=(3, 3),
                stride=(2, 1),
                padding=(1, 1),
                bias=False,
            ),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.layer5 = ResNetBlock(512, out_channels)

        # Height is now preserved at 8 (vs. the previous 4)
        self.pos_encoder = SinusoidalPositionalEncoding2D(
            out_channels, height=8, width=50
        )

    def forward(self, x):
        x = self.relu(self.bn_init(self.conv_init(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        features = self.layer5(x)  # Shape: [B, out_channels, 8, 50]

        features = self.pos_encoder(features)

        batch_size, channels, h, w = features.size()
        flat_features = (
            features.view(batch_size, channels, h * w).permute(0, 2, 1)
        )  # Shape: [B, H*W, C]

        return flat_features, h, w


class CoverageAttention(nn.Module):
    """Additive Attention utilizing Layer-Normalized Cumulative Coverage to

    prevent scale-explosion and tanh input saturation.
    """

    def __init__(
        self,
        encoder_dim,
        decoder_dim,
        attn_dim=256,
        cov_channels=128,
        kernel_size=5,
    ):
        super(CoverageAttention, self).__init__()
        self.W_encoder = nn.Linear(encoder_dim, attn_dim, bias=False)
        self.W_decoder = nn.Linear(decoder_dim, attn_dim, bias=False)

        # Spatial convolution over cumulative scans history
        self.conv_coverage = nn.Conv2d(
            1,
            cov_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )
        self.W_coverage = nn.Linear(cov_channels, attn_dim, bias=False)

        # Layer normalization prevents tanh saturation as coverage values aggregate over time
        self.norm_coverage = nn.LayerNorm(attn_dim)
        self.v_attn = nn.Linear(attn_dim, 1)

    def forward(self, encoder_outputs, decoder_hidden, coverage):
        B, seq_len, _ = encoder_outputs.size()

        enc_proj = self.W_encoder(encoder_outputs)  # [B, seq_len, attn_dim]
        dec_proj = self.W_decoder(decoder_hidden).unsqueeze(
            1
        )  # [B, 1, attn_dim]

        # Spatial 2D extraction over parsed sequence history
        cov_feature = self.conv_coverage(coverage)  # [B, cov_channels, H, W]
        cov_feature = (
            cov_feature.view(B, cov_feature.size(1), -1).permute(0, 2, 1)
        )  # [B, seq_len, cov_channels]
        cov_proj = self.W_coverage(cov_feature)  # [B, seq_len, attn_dim]

        # Normalize cumulative magnitude bounds
        cov_proj = self.norm_coverage(cov_proj)

        # Scale-controlled alignment scoring
        scores = self.v_attn(
            torch.tanh(enc_proj + dec_proj + cov_proj)
        ).squeeze(
            2
        )  # [B, seq_len]
        attention_weights = F.softmax(scores, dim=1)  # [B, seq_len]

        context_vector = torch.bmm(
            attention_weights.unsqueeze(1), encoder_outputs
        ).squeeze(1)

        return context_vector, attention_weights


class RNNDecoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=256,
        encoder_dim=512,
        decoder_dim=512,
        attn_dim=256,
    ):
        super(RNNDecoder, self).__init__()
        self.vocab_size = vocab_size
        self.decoder_dim = decoder_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.attention = CoverageAttention(
            encoder_dim, decoder_dim, attn_dim=attn_dim
        )

        self.lstm_cell = nn.LSTMCell(
            input_size=embed_dim + encoder_dim, hidden_size=decoder_dim
        )

        self.dropout = nn.Dropout(p=0.3)
        self.out_proj = nn.Linear(decoder_dim + encoder_dim, vocab_size)

        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)

    def init_hidden_states(self, encoder_outputs):
        mean_encoder_features = encoder_outputs.mean(dim=1)
        h0 = torch.tanh(self.init_h(mean_encoder_features))
        c0 = torch.tanh(self.init_c(mean_encoder_features))
        return h0, c0

    def forward_step(
        self, prev_token, encoder_outputs, h, c, coverage, height, width
    ):
        embedded = self.embedding(prev_token)
        context, attn_weights = self.attention(encoder_outputs, h, coverage)

        # Update historical representation with the current attention maps
        coverage = coverage + attn_weights.view(
            attn_weights.size(0), 1, height, width
        )

        lstm_input = torch.cat([embedded, context], dim=1)
        h, c = self.lstm_cell(lstm_input, (h, c))

        output_feat = torch.cat([h, context], dim=1)
        output_feat = self.dropout(output_feat)
        logits = self.out_proj(output_feat)

        return logits, h, c, attn_weights, coverage


class HMER_Model(nn.Module):
    """CNN-attention-RNN model for handwritten mathematical expression recognition.

    The model keeps the original training interface, but inference is now:

    1. EOS-aware: decoding stops as soon as every sample in a batch emits EOS.
    2. Batch-safe: samples that finish early are padded and their recurrent state
       and coverage map are frozen while unfinished samples continue.
    3. Grammar-aware when ``token_to_idx`` is supplied: output tokens are
       constrained to alternate between symbols and spatial relations, with EOS
       permitted only after a symbol.

    Passing ``token_to_idx`` does not add trainable parameters and therefore does
    not invalidate checkpoints produced by the previous model implementation.
    """

    DEFAULT_RELATION_TOKENS = frozenset(
        {
            "Right",
            "Above",
            "Below",
            "Inside",
            "Sup",
            "Sub",
            "NoRel",
        }
    )

    def __init__(
        self,
        vocab_size,
        sos_idx,
        eos_idx,
        pad_idx=0,
        embed_dim=256,
        encoder_dim=512,
        decoder_dim=512,
        attn_dim=256,
        token_to_idx=None,
        relation_tokens=None,
    ):
        super(HMER_Model, self).__init__()

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")

        for name, idx in {
            "sos_idx": sos_idx,
            "eos_idx": eos_idx,
            "pad_idx": pad_idx,
        }.items():
            if not 0 <= int(idx) < vocab_size:
                raise ValueError(
                    f"{name}={idx} is outside the vocabulary range "
                    f"[0, {vocab_size - 1}]"
                )

        self.vocab_size = int(vocab_size)
        self.sos_idx = int(sos_idx)
        self.eos_idx = int(eos_idx)
        self.pad_idx = int(pad_idx)
        self.unk_idx = None

        self.encoder = CNNEncoder(out_channels=encoder_dim)
        self.decoder = RNNDecoder(
            vocab_size,
            embed_dim=embed_dim,
            encoder_dim=encoder_dim,
            decoder_dim=decoder_dim,
            attn_dim=attn_dim,
        )

        # These are decoding metadata, not learned model state. ``persistent=False``
        # keeps existing checkpoints fully compatible with this implementation.
        self.register_buffer(
            "_relation_token_mask",
            torch.zeros(vocab_size, dtype=torch.bool),
            persistent=False,
        )
        self.register_buffer(
            "_symbol_token_mask",
            torch.zeros(vocab_size, dtype=torch.bool),
            persistent=False,
        )
        self.register_buffer(
            "_base_decode_token_mask",
            torch.ones(vocab_size, dtype=torch.bool),
            persistent=False,
        )

        # PAD and SOS must never be selected for an unfinished expression.
        self._base_decode_token_mask[self.pad_idx] = False
        self._base_decode_token_mask[self.sos_idx] = False
        self._grammar_constraints_configured = False
        self._configured_relation_tokens = tuple()
        self._missing_relation_tokens = tuple()

        if token_to_idx is not None:
            self.configure_decoding_constraints(
                token_to_idx=token_to_idx,
                relation_tokens=relation_tokens,
            )

    @property
    def grammar_constraints_enabled(self):
        """Whether symbol/relation token masks have been configured."""
        return self._grammar_constraints_configured

    @staticmethod
    def _coerce_token_to_idx(token_to_idx):
        """Accept either a mapping or an object exposing ``token_to_idx``."""
        if hasattr(token_to_idx, "token_to_idx"):
            token_to_idx = token_to_idx.token_to_idx

        if not isinstance(token_to_idx, Mapping):
            raise TypeError(
                "token_to_idx must be a mapping or a vocabulary object with a "
                "token_to_idx mapping"
            )

        return {str(token): int(idx) for token, idx in token_to_idx.items()}

    def configure_decoding_constraints(
        self,
        token_to_idx,
        relation_tokens=None,
    ):
        """Configure symbol/relation masks from the project's vocabulary.

        Parameters
        ----------
        token_to_idx:
            ``Vocabulary.token_to_idx`` or the ``Vocabulary`` object itself.
        relation_tokens:
            Optional iterable overriding ``DEFAULT_RELATION_TOKENS``.

        Returns
        -------
        dict
            Diagnostic information listing the relation tokens that were found
            and those absent from the vocabulary.
        """
        mapping = self._coerce_token_to_idx(token_to_idx)
        relation_tokens = set(
            self.DEFAULT_RELATION_TOKENS
            if relation_tokens is None
            else relation_tokens
        )

        for token, idx in mapping.items():
            if not 0 <= idx < self.vocab_size:
                raise ValueError(
                    f"Vocabulary index for token {token!r} is {idx}, but the "
                    f"model vocabulary size is {self.vocab_size}"
                )

        found_relation_tokens = sorted(
            token for token in relation_tokens if token in mapping
        )
        missing_relation_tokens = sorted(
            token for token in relation_tokens if token not in mapping
        )

        if not found_relation_tokens:
            raise ValueError(
                "No spatial-relation tokens were found in token_to_idx. "
                "Pass the correct training vocabulary or explicitly provide "
                "relation_tokens."
            )

        relation_ids = [mapping[token] for token in found_relation_tokens]

        self._relation_token_mask.zero_()
        self._relation_token_mask[relation_ids] = True

        special_ids = {self.pad_idx, self.sos_idx, self.eos_idx}
        self.unk_idx = mapping.get("<UNK>")
        if self.unk_idx is not None:
            special_ids.add(self.unk_idx)

        symbol_mask = ~self._relation_token_mask
        for idx in special_ids:
            symbol_mask[idx] = False
        self._symbol_token_mask.copy_(symbol_mask)

        self._base_decode_token_mask.fill_(True)
        self._base_decode_token_mask[self.pad_idx] = False
        self._base_decode_token_mask[self.sos_idx] = False
        if self.unk_idx is not None:
            self._base_decode_token_mask[self.unk_idx] = False

        if not bool(self._symbol_token_mask.any()):
            raise ValueError("No symbol tokens remain after building token masks")

        self._configured_relation_tokens = tuple(found_relation_tokens)
        self._missing_relation_tokens = tuple(missing_relation_tokens)
        self._grammar_constraints_configured = True

        return {
            "relation_tokens": self._configured_relation_tokens,
            "missing_relation_tokens": self._missing_relation_tokens,
        }

    def _mask_logits_for_decoding(
        self,
        logits,
        expect_symbol,
        generated_count,
        finished,
        use_grammar,
        min_decode_symbols,
        eos_logit_bias,
    ):
        """Mask invalid next-token classes without modifying raw model outputs."""
        batch_size, vocab_size = logits.shape
        if vocab_size != self.vocab_size:
            raise RuntimeError(
                f"Decoder returned {vocab_size} classes, expected {self.vocab_size}"
            )

        if expect_symbol.shape != (batch_size,):
            raise ValueError("expect_symbol must have shape [batch_size]")
        if generated_count.shape != (batch_size,):
            raise ValueError("generated_count must have shape [batch_size]")
        if finished.shape != (batch_size,):
            raise ValueError("finished must have shape [batch_size]")

        if use_grammar:
            relation_or_eos = self._relation_token_mask.clone()
            relation_or_eos[self.eos_idx] = True

            allowed = torch.where(
                expect_symbol.unsqueeze(1),
                self._symbol_token_mask.unsqueeze(0),
                relation_or_eos.unsqueeze(0),
            ).expand(batch_size, -1).clone()

            # EOS is legal only in a relation slot and only after enough symbols.
            eos_allowed = (~expect_symbol) & (
                generated_count >= min_decode_symbols
            )
            allowed[:, self.eos_idx] &= eos_allowed
        else:
            allowed = self._base_decode_token_mask.unsqueeze(0).expand(
                batch_size, -1
            ).clone()
            # Without grammar metadata, interpret min_decode_symbols as a minimum
            # number of generated non-EOS tokens before termination is allowed.
            allowed[:, self.eos_idx] &= (
                generated_count >= min_decode_symbols
            )

        # Finished rows remain in the batch only while another row is active.
        # Force PAD for those rows and freeze their recurrent state separately.
        if bool(finished.any()):
            allowed[finished] = False
            allowed[finished, self.pad_idx] = True

        masked_logits = logits.masked_fill(~allowed, float("-inf"))

        if eos_logit_bias != 0.0:
            eos_rows = allowed[:, self.eos_idx] & (~finished)
            masked_logits[eos_rows, self.eos_idx] += float(eos_logit_bias)

        if not bool(torch.isfinite(masked_logits).any(dim=1).all()):
            raise RuntimeError(
                "A decoding row has no valid token. Check the configured "
                "relation tokens and special-token indices."
            )

        return masked_logits

    @staticmethod
    def _get_banned_ngram_tokens(sequence, ngram_size):
        """Return tokens that would recreate an existing n-gram."""
        if ngram_size <= 0:
            return set()
        if ngram_size == 1:
            return set(sequence)
        if len(sequence) + 1 < ngram_size:
            return set()

        prefix = tuple(sequence[-(ngram_size - 1) :])
        banned = set()
        last_start = len(sequence) - ngram_size + 1
        for start in range(last_start + 1):
            if tuple(sequence[start : start + ngram_size - 1]) == prefix:
                banned.add(sequence[start + ngram_size - 1])
        return banned

    def _apply_no_repeat_ngram_mask(
        self,
        logits,
        generated_sequences,
        finished,
        ngram_size,
    ):
        if ngram_size <= 0:
            return logits

        masked_logits = logits.clone()
        for row, sequence in enumerate(generated_sequences):
            if bool(finished[row]):
                continue

            banned = self._get_banned_ngram_tokens(sequence, ngram_size)
            banned = [
                idx for idx in banned if 0 <= int(idx) < self.vocab_size
            ]
            if not banned:
                continue

            original_row = masked_logits[row].clone()
            masked_logits[row, banned] = float("-inf")

            # Do not let an aggressive n-gram setting eliminate every legal token.
            if not bool(torch.isfinite(masked_logits[row]).any()):
                masked_logits[row] = original_row

        return masked_logits

    def _forward_training(
        self,
        images,
        targets,
        teacher_forcing_ratio,
        constrained_decoding,
        min_decode_symbols,
        eos_logit_bias,
    ):
        batch_size = images.size(0)
        encoder_outputs, h_feat, w_feat = self.encoder(images)
        h, c = self.decoder.init_hidden_states(encoder_outputs)

        target_len = targets.size(1)
        if target_len < 2:
            raise ValueError("targets must contain at least SOS and one output token")

        all_predicted_logits = []
        all_attentions = []

        coverage = torch.zeros(
            batch_size, 1, h_feat, w_feat, device=images.device
        )
        curr_token = torch.full(
            (batch_size,),
            self.sos_idx,
            dtype=torch.long,
            device=images.device,
        )

        use_grammar = (
            constrained_decoding and self._grammar_constraints_configured
        )
        finished_for_mask = torch.zeros(
            batch_size, dtype=torch.bool, device=images.device
        )

        for t in range(1, target_len):
            logits, h, c, attn_weights, coverage = self.decoder.forward_step(
                curr_token,
                encoder_outputs,
                h,
                c,
                coverage,
                h_feat,
                w_feat,
            )

            # Keep raw logits for CrossEntropyLoss. Hard grammar masking the
            # training logits is incompatible with ordinary label smoothing,
            # because smoothing assigns probability mass to every vocabulary class.
            all_predicted_logits.append(logits.unsqueeze(1))
            all_attentions.append(attn_weights.unsqueeze(1))

            selection_logits = logits
            if use_grammar:
                # The target representation is symbol, relation, symbol, ... .
                # t=1 therefore predicts a symbol; t=2 predicts relation/EOS.
                expect_symbol = torch.full(
                    (batch_size,),
                    t % 2 == 1,
                    dtype=torch.bool,
                    device=images.device,
                )
                symbols_before_step = torch.full(
                    (batch_size,),
                    t // 2,
                    dtype=torch.long,
                    device=images.device,
                )
                selection_logits = self._mask_logits_for_decoding(
                    logits=logits,
                    expect_symbol=expect_symbol,
                    generated_count=symbols_before_step,
                    finished=finished_for_mask,
                    use_grammar=True,
                    min_decode_symbols=min_decode_symbols,
                    eos_logit_bias=eos_logit_bias,
                )

            predicted_token = selection_logits.argmax(dim=-1)
            gt_token = targets[:, t]
            is_pad = gt_token.eq(self.pad_idx)

            if teacher_forcing_ratio <= 0.0:
                next_token = predicted_token
            elif teacher_forcing_ratio >= 1.0:
                next_token = gt_token
            else:
                # Per-sample scheduled sampling avoids forcing the entire batch to
                # make the same teacher-forcing decision at a time step.
                use_teacher = torch.rand(
                    batch_size, device=images.device
                ) < teacher_forcing_ratio
                next_token = torch.where(
                    use_teacher,
                    gt_token,
                    predicted_token,
                )

            # Once a target is padded, feed PAD rather than an arbitrary free-run
            # token. Its subsequent loss positions are already ignored.
            curr_token = torch.where(
                is_pad,
                torch.full_like(next_token, self.pad_idx),
                next_token,
            )

        return (
            torch.cat(all_predicted_logits, dim=1),
            torch.cat(all_attentions, dim=1),
        )

    def _forward_inference(
        self,
        images,
        max_len,
        constrained_decoding,
        min_decode_symbols,
        eos_logit_bias,
        no_repeat_ngram_size,
    ):
        if max_len < 2:
            raise ValueError("max_len must be at least 2")
        if min_decode_symbols < 0:
            raise ValueError("min_decode_symbols cannot be negative")
        if no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size cannot be negative")

        batch_size = images.size(0)
        encoder_outputs, h_feat, w_feat = self.encoder(images)
        h, c = self.decoder.init_hidden_states(encoder_outputs)

        coverage = torch.zeros(
            batch_size, 1, h_feat, w_feat, device=images.device
        )
        curr_token = torch.full(
            (batch_size,),
            self.sos_idx,
            dtype=torch.long,
            device=images.device,
        )

        finished = torch.zeros(
            batch_size, dtype=torch.bool, device=images.device
        )
        expect_symbol = torch.ones(
            batch_size, dtype=torch.bool, device=images.device
        )
        generated_symbols = torch.zeros(
            batch_size, dtype=torch.long, device=images.device
        )
        generated_tokens = torch.zeros(
            batch_size, dtype=torch.long, device=images.device
        )
        generated_sequences = [[] for _ in range(batch_size)]

        all_predicted_logits = []
        all_attentions = []
        use_grammar = (
            constrained_decoding and self._grammar_constraints_configured
        )

        # max_len includes the initial SOS position, matching the previous API.
        for _ in range(1, max_len):
            previously_finished = finished.clone()
            previous_h = h
            previous_c = c
            previous_coverage = coverage

            (
                raw_logits,
                next_h,
                next_c,
                attn_weights,
                next_coverage,
            ) = self.decoder.forward_step(
                curr_token,
                encoder_outputs,
                h,
                c,
                coverage,
                h_feat,
                w_feat,
            )

            # Do not let already-completed samples continue changing state while
            # other samples in the same batch are still decoding.
            h = torch.where(
                previously_finished.unsqueeze(1), previous_h, next_h
            )
            c = torch.where(
                previously_finished.unsqueeze(1), previous_c, next_c
            )
            coverage = torch.where(
                previously_finished.view(-1, 1, 1, 1),
                previous_coverage,
                next_coverage,
            )
            attn_weights = torch.where(
                previously_finished.unsqueeze(1),
                torch.zeros_like(attn_weights),
                attn_weights,
            )

            generated_count = (
                generated_symbols if use_grammar else generated_tokens
            )
            decode_logits = self._mask_logits_for_decoding(
                logits=raw_logits,
                expect_symbol=expect_symbol,
                generated_count=generated_count,
                finished=previously_finished,
                use_grammar=use_grammar,
                min_decode_symbols=min_decode_symbols,
                eos_logit_bias=eos_logit_bias,
            )
            decode_logits = self._apply_no_repeat_ngram_mask(
                logits=decode_logits,
                generated_sequences=generated_sequences,
                finished=previously_finished,
                ngram_size=no_repeat_ngram_size,
            )

            next_token = decode_logits.argmax(dim=-1)
            all_predicted_logits.append(decode_logits.unsqueeze(1))
            all_attentions.append(attn_weights.unsqueeze(1))

            active = ~previously_finished
            emitted_eos = active & next_token.eq(self.eos_idx)

            if use_grammar:
                emitted_symbol = active & expect_symbol & (~emitted_eos)
                emitted_relation = active & (~expect_symbol) & (~emitted_eos)

                generated_symbols = generated_symbols + emitted_symbol.long()
                expect_symbol = torch.where(
                    emitted_symbol,
                    torch.zeros_like(expect_symbol),
                    expect_symbol,
                )
                expect_symbol = torch.where(
                    emitted_relation,
                    torch.ones_like(expect_symbol),
                    expect_symbol,
                )
            else:
                generated_tokens = generated_tokens + (
                    active & (~emitted_eos)
                ).long()

            for row in range(batch_size):
                if bool(active[row]):
                    generated_sequences[row].append(int(next_token[row].item()))

            finished = previously_finished | emitted_eos
            curr_token = torch.where(
                finished,
                torch.full_like(next_token, self.pad_idx),
                next_token,
            )

            if bool(finished.all()):
                break

        return (
            torch.cat(all_predicted_logits, dim=1),
            torch.cat(all_attentions, dim=1),
        )

    def forward(
        self,
        images,
        targets=None,
        max_len=150,
        teacher_forcing_ratio=0.5,
        constrained_decoding=True,
        min_decode_symbols=1,
        eos_logit_bias=0.0,
        no_repeat_ngram_size=0,
    ):
        """Run training/validation or EOS-aware autoregressive inference.

        ``targets is not None``
            Returns one raw-logit step for every target position after SOS, so
            the existing training loss shape remains unchanged.

        ``targets is None``
            Performs greedy autoregressive decoding and returns as soon as all
            batch elements emit EOS. Finished rows are PAD-filled if another row
            requires more steps.

        Grammar constraints are activated only when the model was constructed
        with ``token_to_idx`` or ``configure_decoding_constraints`` was called.
        ``eos_logit_bias`` and ``no_repeat_ngram_size`` are inference controls;
        leave them at zero for unmodified model probabilities.
        """
        if not 0.0 <= teacher_forcing_ratio <= 1.0:
            raise ValueError("teacher_forcing_ratio must be in [0, 1]")

        if targets is not None:
            return self._forward_training(
                images=images,
                targets=targets,
                teacher_forcing_ratio=teacher_forcing_ratio,
                constrained_decoding=constrained_decoding,
                min_decode_symbols=min_decode_symbols,
                eos_logit_bias=eos_logit_bias,
            )

        return self._forward_inference(
            images=images,
            max_len=max_len,
            constrained_decoding=constrained_decoding,
            min_decode_symbols=min_decode_symbols,
            eos_logit_bias=eos_logit_bias,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )

    def greedy_decode(
        self,
        images,
        max_len=150,
        constrained_decoding=True,
        min_decode_symbols=1,
        eos_logit_bias=0.0,
        no_repeat_ngram_size=0,
    ):
        """Return decoded token IDs plus lengths and EOS-completion flags.

        Returns
        -------
        token_ids: torch.LongTensor [B, T]
            Includes EOS when emitted and PAD after EOS for early-finished rows.
        lengths: torch.LongTensor [B]
            Number of returned tokens through EOS, or T when EOS was not emitted.
        completed: torch.BoolTensor [B]
            True exactly when EOS was emitted before the decoding ceiling.
        attentions: torch.Tensor [B, T, H*W]
        """
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                logits, attentions = self.forward(
                    images=images,
                    targets=None,
                    max_len=max_len,
                    teacher_forcing_ratio=0.0,
                    constrained_decoding=constrained_decoding,
                    min_decode_symbols=min_decode_symbols,
                    eos_logit_bias=eos_logit_bias,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                )
                token_ids = logits.argmax(dim=-1)
        finally:
            self.train(was_training)

        eos_positions = token_ids.eq(self.eos_idx)
        completed = eos_positions.any(dim=1)
        first_eos = eos_positions.long().argmax(dim=1) + 1
        full_lengths = torch.full_like(first_eos, token_ids.size(1))
        lengths = torch.where(completed, first_eos, full_lengths)

        return token_ids, lengths, completed, attentions

    @staticmethod
    def _length_normalized_score(log_prob, generated_length, alpha):
        if alpha <= 0.0:
            return log_prob
        length_penalty = ((5.0 + generated_length) / 6.0) ** alpha
        return log_prob / length_penalty

    def beam_search(
        self,
        image,
        beam_size=3,
        max_len=150,
        constrained_decoding=True,
        min_decode_symbols=1,
        eos_logit_bias=0.0,
        no_repeat_ngram_size=0,
        length_penalty_alpha=0.0,
    ):
        """EOS-aware beam search for a single image.

        Unlike the previous implementation, the final generated token is removed
        only when it is actually EOS. A max-length hypothesis therefore retains
        its final symbol instead of silently dropping it.
        """
        if beam_size < 1:
            raise ValueError("beam_size must be at least 1")
        if max_len < 2:
            raise ValueError("max_len must be at least 2")
        if min_decode_symbols < 0:
            raise ValueError("min_decode_symbols cannot be negative")
        if no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size cannot be negative")
        if length_penalty_alpha < 0.0:
            raise ValueError("length_penalty_alpha cannot be negative")

        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                batch_size = image.size(0)
                if batch_size != 1:
                    raise ValueError(
                        "beam_search currently requires image batch size 1"
                    )

                encoder_outputs, h_feat, w_feat = self.encoder(image)
                h, c = self.decoder.init_hidden_states(encoder_outputs)
                coverage = torch.zeros(
                    batch_size,
                    1,
                    h_feat,
                    w_feat,
                    device=image.device,
                )

                use_grammar = (
                    constrained_decoding
                    and self._grammar_constraints_configured
                )

                # Tuple fields:
                # (log_prob, sequence, h, c, coverage, expect_symbol,
                #  generated_symbols, generated_tokens, finished)
                beams = [
                    (
                        0.0,
                        [self.sos_idx],
                        h,
                        c,
                        coverage,
                        True,
                        0,
                        0,
                        False,
                    )
                ]

                def rank(beam):
                    generated_length = max(1, len(beam[1]) - 1)
                    return self._length_normalized_score(
                        beam[0], generated_length, length_penalty_alpha
                    )

                for _ in range(1, max_len):
                    candidates = []

                    for beam in beams:
                        (
                            log_prob,
                            sequence,
                            h_state,
                            c_state,
                            cov_state,
                            expect_symbol_value,
                            symbol_count,
                            token_count,
                            is_finished,
                        ) = beam

                        if is_finished:
                            candidates.append(beam)
                            continue

                        curr_token = torch.tensor(
                            [sequence[-1]],
                            dtype=torch.long,
                            device=image.device,
                        )
                        (
                            raw_logits,
                            next_h,
                            next_c,
                            _,
                            next_cov,
                        ) = self.decoder.forward_step(
                            curr_token,
                            encoder_outputs,
                            h_state,
                            c_state,
                            cov_state,
                            h_feat,
                            w_feat,
                        )

                        expect_symbol_tensor = torch.tensor(
                            [expect_symbol_value],
                            dtype=torch.bool,
                            device=image.device,
                        )
                        generated_count = torch.tensor(
                            [symbol_count if use_grammar else token_count],
                            dtype=torch.long,
                            device=image.device,
                        )
                        unfinished = torch.zeros(
                            1, dtype=torch.bool, device=image.device
                        )

                        decode_logits = self._mask_logits_for_decoding(
                            logits=raw_logits,
                            expect_symbol=expect_symbol_tensor,
                            generated_count=generated_count,
                            finished=unfinished,
                            use_grammar=use_grammar,
                            min_decode_symbols=min_decode_symbols,
                            eos_logit_bias=eos_logit_bias,
                        )
                        decode_logits = self._apply_no_repeat_ngram_mask(
                            logits=decode_logits,
                            generated_sequences=[sequence[1:]],
                            finished=unfinished,
                            ngram_size=no_repeat_ngram_size,
                        )

                        log_probs = F.log_softmax(
                            decode_logits, dim=-1
                        ).squeeze(0)
                        finite_count = int(
                            torch.isfinite(log_probs).sum().item()
                        )
                        top_k = min(beam_size, finite_count)
                        top_probs, top_indices = log_probs.topk(top_k)

                        for probability, index in zip(
                            top_probs.tolist(), top_indices.tolist()
                        ):
                            emitted_eos = index == self.eos_idx
                            next_expect_symbol = expect_symbol_value
                            next_symbol_count = symbol_count
                            next_token_count = token_count

                            if use_grammar and not emitted_eos:
                                if expect_symbol_value:
                                    next_symbol_count += 1
                                    next_expect_symbol = False
                                else:
                                    next_expect_symbol = True
                            elif not use_grammar and not emitted_eos:
                                next_token_count += 1

                            candidates.append(
                                (
                                    log_prob + float(probability),
                                    sequence + [int(index)],
                                    next_h,
                                    next_c,
                                    next_cov,
                                    next_expect_symbol,
                                    next_symbol_count,
                                    next_token_count,
                                    emitted_eos,
                                )
                            )

                    beams = sorted(candidates, key=rank, reverse=True)[
                        :beam_size
                    ]

                    if all(beam[-1] for beam in beams):
                        break

                completed_beams = [beam for beam in beams if beam[-1]]
                final_pool = completed_beams if completed_beams else beams
                best_beam = max(final_pool, key=rank)
                best_sequence = best_beam[1][1:]  # Strip SOS.

                if best_sequence and best_sequence[-1] == self.eos_idx:
                    best_sequence = best_sequence[:-1]

                return best_sequence
        finally:
            self.train(was_training)


