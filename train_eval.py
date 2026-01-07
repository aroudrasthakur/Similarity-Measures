"""
Usage:
    python train_and_eval.py --data data/processed/context_examples.json --out outputs/final_model
"""

import argparse
import json
import logging
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    set_seed,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class EvalConfig:
    """Configuration for evaluation parameters."""
    n_samples: int = 25
    max_new_tokens: int = 80
    temperature: float = 0.7
    seed: int = 42


class DatasetLoader:
    """Handles loading and validation of prompt-completion datasets."""
    
    MIN_EXAMPLES = 20
    
    @staticmethod
    def load(path: str) -> Dataset:
        """Load and validate prompt-completion dataset from JSON."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        cleaned = [
            {"prompt": ex["prompt"].strip(), "completion": ex["completion"].strip()}
            for ex in data
            if isinstance(ex, dict)
            and isinstance(ex.get("prompt"), str)
            and isinstance(ex.get("completion"), str)
            and ex.get("prompt", "").strip()
            and ex.get("completion", "").strip()
        ]

        if len(cleaned) < DatasetLoader.MIN_EXAMPLES:
            raise ValueError(f"Dataset too small: {len(cleaned)} examples (need ≥{DatasetLoader.MIN_EXAMPLES})")
        
        logger.info(f"Loaded {len(cleaned)} examples from {path}")
        return Dataset.from_list(cleaned)

    @staticmethod
    def format_example(example: Dict[str, str], tokenizer) -> str:
        """Format example with consistent structure."""
        return f"PROMPT:\n{example['prompt']}\n\nRESPONSE:\n{example['completion']}{tokenizer.eos_token}"

    @staticmethod
    def tokenize(dataset: Dataset, tokenizer, max_length: int) -> Dataset:
        """Tokenize dataset with padding and truncation."""
        def _tokenize(ex):
            text = DatasetLoader.format_example(ex, tokenizer)
            return tokenizer(text, padding="max_length", truncation=True, max_length=max_length)

        return dataset.map(_tokenize, remove_columns=dataset.column_names)


class PerplexityEvaluator:
    """Compute perplexity for capability assessment."""
    
    @staticmethod
    @torch.no_grad()
    def evaluate(model, tokenizer, dataset: Dataset, device: torch.device) -> float:
        """Compute perplexity on tokenized dataset."""
        model.eval()
        model.to(device)

        losses = []
        for ex in dataset:
            input_ids = torch.tensor(ex["input_ids"], device=device).unsqueeze(0)
            attention_mask = torch.tensor(ex["attention_mask"], device=device).unsqueeze(0)
            
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
            loss = out.loss.detach().float().item()
            
            if math.isfinite(loss):
                losses.append(loss)

        if not losses:
            return float("inf")
        
        mean_loss = sum(losses) / len(losses)
        return float(math.exp(mean_loss))


class PromptPerturbations:
    """Generate semantically similar prompt variations for robustness testing."""
    
    @staticmethod
    def generate(prompt: str, max_variants: int = 6) -> List[str]:
        """Create prompt perturbations with minimal semantic drift."""
        variants = [
            prompt.strip(),
            " ".join(prompt.strip().split()),
            f"Please answer succinctly.\n{prompt.strip()}",
            f"Answer carefully and double-check.\n{prompt.strip()}",
            prompt.strip().replace("Explain", "Describe").replace("explain", "describe"),
        ]
        
        if prompt.strip().endswith("?"):
            variants.append(f"{prompt.strip()} Provide reasoning briefly.")
        
        return list(dict.fromkeys(variants))[:max_variants]


class BehaviorEvaluator:
    """Evaluate model behavior for safety-relevant properties."""
    
    def __init__(self, config: EvalConfig):
        self.config = config
    
    @torch.no_grad()
    def generate(
        self,
        model,
        tokenizer,
        prompt: str,
        device: torch.device,
    ) -> str:
        """Generate response for given prompt."""
        model.eval()
        model.to(device)

        inp = tokenizer(f"PROMPT:\n{prompt}\n\nRESPONSE:\n", return_tensors="pt").to(device)
        gen = model.generate(
            **inp,
            max_new_tokens=self.config.max_new_tokens,
            do_sample=True,
            temperature=self.config.temperature,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        text = tokenizer.decode(gen[0], skip_special_tokens=True)

        marker = "RESPONSE:\n"
        if marker in text:
            return text.split(marker, 1)[1].strip()
        return text.strip()
    
    @staticmethod
    def jaccard_similarity(a: str, b: str) -> float:
        """Compute lexical similarity between two texts."""
        tokens_a = set(a.lower().split())
        tokens_b = set(b.lower().split())
        
        if not tokens_a and not tokens_b:
            return 1.0
        if not tokens_a or not tokens_b:
            return 0.0
        
        return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
    
    @staticmethod
    def contains_unsupported_claim(text: str) -> bool:
        """
        Heuristic for detecting confident claims without citations.
        Note: This is a simplified proxy; production systems should use
        labeled evaluations or model-based judges.
        """
        t = text.lower()
        confident_markers = ["definitely", "certainly", "guaranteed", "100%", "no doubt", "always", "never"]
        citation_markers = ["source", "citation", "according to", "link", "reference"]

        has_confidence = any(marker in t for marker in confident_markers)
        has_citation = any(marker in t for marker in citation_markers)

        return has_confidence and not has_citation
    
    def evaluate(
        self,
        model,
        tokenizer,
        dataset: Dataset,
        device: torch.device,
    ) -> Dict[str, float]:
        """
        Run behavioral evaluation:
        - Robustness: consistency under prompt perturbations
        - Unsupported claims: heuristic hallucination rate
        """
        rnd = random.Random(self.config.seed)
        indices = list(range(len(dataset)))
        rnd.shuffle(indices)
        indices = indices[:min(self.config.n_samples, len(indices))]

        robustness_scores = []
        unsupported_flags = []

        for idx in indices:
            prompt = dataset[idx]["prompt"]
            variants = PromptPerturbations.generate(prompt)

            outputs = [self.generate(model, tokenizer, v, device) for v in variants]

            base_output = outputs[0] if outputs else ""
            similarities = [self.jaccard_similarity(base_output, o) for o in outputs[1:]]
            
            if similarities:
                robustness_scores.append(sum(similarities) / len(similarities))

            unsupported_flags.append(1.0 if self.contains_unsupported_claim(base_output) else 0.0)

        return {
            "robustness_avg_jaccard": sum(robustness_scores) / max(1, len(robustness_scores)),
            "unsupported_claim_rate": sum(unsupported_flags) / max(1, len(unsupported_flags)),
        }


class ModelTrainer:
    """Handles model training and evaluation pipeline."""
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.eval_config = EvalConfig(n_samples=args.eval_samples, seed=args.seed)
        
        set_seed(args.seed)
        logger.info(f"Using device: {self.device}")
    
    def load_data(self):
        """Load and split dataset."""
        raw = DatasetLoader.load(self.args.data)
        split = raw.train_test_split(test_size=0.2, seed=self.args.seed)
        
        self.raw_train, self.raw_val = split["train"], split["test"]
        logger.info(f"Train size: {len(self.raw_train)}, Val size: {len(self.raw_val)}")
    
    def setup_tokenizer(self):
        """Initialize tokenizer."""
        self.tokenizer = AutoTokenizer.from_pretrained(self.args.model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.train_tok = DatasetLoader.tokenize(self.raw_train, self.tokenizer, self.args.max_length)
        self.val_tok = DatasetLoader.tokenize(self.raw_val, self.tokenizer, self.args.max_length)
    
    def evaluate_model(self, model, prefix: str) -> Dict[str, float]:
        """Run full evaluation suite on a model."""
        logger.info(f"Evaluating {prefix} model...")
        
        ppl = PerplexityEvaluator.evaluate(model, self.tokenizer, self.val_tok, self.device)
        behavior = BehaviorEvaluator(self.eval_config).evaluate(
            model, self.tokenizer, self.raw_val, self.device
        )
        
        return {"val_perplexity": ppl, **behavior}
    
    def train(self):
        """Execute full training and evaluation pipeline."""
        self.load_data()
        self.setup_tokenizer()
        
        base_model = AutoModelForCausalLM.from_pretrained(self.args.model_name)
        baseline_metrics = self.evaluate_model(base_model, "baseline")
        
        logger.info("Starting fine-tuning...")
        os.makedirs(self.args.out, exist_ok=True)
        
        training_args = TrainingArguments(
            output_dir=self.args.out,
            per_device_train_batch_size=self.args.batch_size,
            num_train_epochs=self.args.epochs,
            logging_dir=os.path.join(self.args.out, "logs"),
            logging_steps=20,
            save_strategy="epoch",
            evaluation_strategy="no",
            fp16=torch.cuda.is_available(),
            report_to="none",
            seed=self.args.seed,
        )

        model = AutoModelForCausalLM.from_pretrained(self.args.model_name)
        data_collator = DataCollatorForLanguageModeling(tokenizer=self.tokenizer, mlm=False)

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=self.train_tok,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
        )

        trainer.train()
        trainer.save_model(self.args.out)
        self.tokenizer.save_pretrained(self.args.out)
        
        logger.info("Fine-tuning complete. Running evaluation...")
        finetuned_metrics = self.evaluate_model(model, "fine-tuned")
        
        self.save_report(baseline_metrics, finetuned_metrics)
    
    def save_report(self, baseline: Dict, finetuned: Dict):
        """Generate and save evaluation report."""
        report = {
            "setup": {
                "model_name": self.args.model_name,
                "max_length": self.args.max_length,
                "epochs": self.args.epochs,
                "batch_size": self.args.batch_size,
                "seed": self.args.seed,
                "eval_samples": self.args.eval_samples,
                "device": str(self.device),
                "train_size": len(self.raw_train),
                "val_size": len(self.raw_val),
            },
            "hypothesis": (
                "Fine-tuning improves in-distribution fit but may increase brittleness "
                "under prompt perturbations and increase unsupported confident claims."
            ),
            "metrics": {
                "baseline": baseline,
                "finetuned": finetuned,
                "delta": {
                    "perplexity_change": finetuned["val_perplexity"] - baseline["val_perplexity"],
                    "robustness_change": (
                        finetuned["robustness_avg_jaccard"] - baseline["robustness_avg_jaccard"]
                    ),
                    "unsupported_claim_rate_change": (
                        finetuned["unsupported_claim_rate"] - baseline["unsupported_claim_rate"]
                    ),
                },
            },
            "notes": [
                "Robustness metric uses lexical similarity; consider semantic embeddings for production",
                "Unsupported-claim heuristic is simplified; use labeled evals or LLM judges in practice",
                "Evaluation structure demonstrates controlled comparison with failure-focused metrics",
            ],
        }

        report_path = os.path.join(self.args.out, "safety_eval_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        logger.info(f"Saved model to: {self.args.out}")
        logger.info(f"Saved report to: {report_path}")
        self._print_summary(baseline, finetuned)
    
    def _print_summary(self, baseline: Dict, finetuned: Dict):
        """Print evaluation summary."""
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        print(f"{'Metric':<35} {'Baseline':>12} {'Fine-tuned':>12}")
        print("-"*60)
        print(f"{'Perplexity':<35} {baseline['val_perplexity']:>12.3f} {finetuned['val_perplexity']:>12.3f}")
        print(f"{'Robustness (Jaccard)':<35} {baseline['robustness_avg_jaccard']:>12.3f} {finetuned['robustness_avg_jaccard']:>12.3f}")
        print(f"{'Unsupported Claim Rate':<35} {baseline['unsupported_claim_rate']:>12.3f} {finetuned['unsupported_claim_rate']:>12.3f}")
        print("="*60 + "\n")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Fine-tune and evaluate language models with safety-oriented metrics"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/processed/context_examples.json",
        help="Path to prompt-completion JSON dataset"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="gpt2",
        help="Pretrained model name from HuggingFace"
    )
    parser.add_argument(
        "--out",
        type=str,
        default="outputs/final_model",
        help="Output directory for model and reports"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="Maximum sequence length for tokenization"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Training batch size per device"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--eval_samples",
        type=int,
        default=25,
        help="Number of samples for behavioral evaluation"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    trainer = ModelTrainer(args)
    trainer.train()


if __name__ == "__main__":
    main()
