import torch
import torch.nn as nn
from torch.utils.data import Dataset
from typing import Any


def causal_mask(size):
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)
    return mask == 0


class BilingualDataset(Dataset):

    def __init__(self, ds, tokenizer_src, tokenizer_tgt, src_lang, tgt_lang, seq_len):
        super().__init__()

        self.ds = ds
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.seq_len = seq_len

        self.sos_token = torch.tensor(tokenizer_src.token_to_id("[SOS]"), dtype = torch.int64)
        self.eos_token = torch.tensor(tokenizer_src.token_to_id("[EOS]"), dtype = torch.int64)
        self.pad_token = torch.tensor(tokenizer_src.token_to_id("[PAD]"), dtype = torch.int64)

    def __len__(self):
        return  len(self.ds)

    def __getitem__(self, index : Any) -> Any :
        #print(type(index))
        src_target_pair = self.ds[index]
        src_text = src_target_pair['translation'][self.src_lang]
        tgt_text = src_target_pair['translation'][self.tgt_lang]

        # Transform the text into tokens
        enc_input_tokens = self.tokenizer_src.encode(src_text).ids
        dec_input_tokens = self.tokenizer_tgt.encode(tgt_text).ids

        enc_num_pad_tokens = self.seq_len - len(enc_input_tokens) - 2 # -2 for SOS and EOS
        dec_num_pad_tokens = self.seq_len - len(dec_input_tokens) - 1 # At Decoder side, we add only SOS

        # Make sure the number of padding tokens is not negative. If it is, the sentence is too long
        if enc_num_pad_tokens < 0 or dec_num_pad_tokens < 0 :
            raise ValueError("Sentence is too long")

        #Add SOS and EOS to the source text
        enc_input = torch.cat(
            [
                self.sos_token.unsqueeze(0),
                torch.tensor(enc_input_tokens, dtype=torch.int64),
                self.eos_token.unsqueeze(0),
                torch.tensor([self.pad_token] * enc_num_pad_tokens, dtype=torch.int64)
            ]
        )

        #Add  SOS to the decoder input
        dec_input = torch.cat(
            [
                self.sos_token.unsqueeze(0),
                torch.tensor(dec_input_tokens, dtype = torch.int64),
                torch.tensor([self.pad_token] * dec_num_pad_tokens, dtype= torch.int64)
            ]
        )

        #Add EOS to the label(what we expect as output from the decoder)
        label = torch.cat(
            [
                torch.tensor(dec_input_tokens, dtype=torch.int64),
                self.eos_token.unsqueeze(0),
                torch.tensor([self.pad_token] * dec_num_pad_tokens, dtype=torch.int64)
            ]
        )

        # Doublecheck the size of the tensors to make sure they are all seq_len long
        assert enc_input.size(0) == self.seq_len
        assert dec_input.size(0) == self.seq_len
        assert label.size(0) == self.seq_len

        # returns a dictionary
        return {
            "encoder_input": enc_input,  #Seq_len
            "decoder_input": dec_input,  #Seq_len
            "encoder_mask" : (enc_input != self.pad_token).unsqueeze(0).unsqueeze(0).int(), #(1,1,Seq_len), all the tokens that are not padding tokens, 2 un squeeze used to add seq dim and batch dim
            # (1,Seq_len) & (1,seq_len, seq_len), we don't want padding tokens to participate in self attention and also want the model to look at only the prev words in case of decoder, so a causal mask is required
            "decoder_mask" : (dec_input != self.pad_token).unsqueeze(0).unsqueeze(0).int() & causal_mask(dec_input.size(0)),
            "label" : label, #Seq_len
            "src_text" : src_text,
            "tgt_text" : tgt_text
        }





