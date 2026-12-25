import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(".").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ToTConfig
from tot_engine import BeamSearchEngine, AnswerSynthesizer
from tot_engine.gguf_llm import GGUFLLM
from utils import setup_logging, set_seed

def main():
    set_seed(42)
    logger = setup_logging(verbose=True)
    
    config = ToTConfig(
        beam_width=2,
        max_depth=3,
        n_candidates=2,
        use_llm_scoring=True,  
        verbose=True,
        seed=42,
    )
    
    logger.info("Setting up GGUFLLM...")
    llm = GGUFLLM()
    
    problems = [
        {"id": 1, "problem": "If 64-65=201, 32-17=115, what is 28-41?"},
        {"id": 2, "problem": "Convert 1994 to Roman numerals."},
        {"id": 3, "problem": "Given the sequence 2, 4, 8, 16, what is the next number?"}
    ]
    
    report_lines = []
    report_lines.append("# Evaluation Report for NVIDIA-Nemotron-3-Nano-4B-GGUF")
    report_lines.append("\n## Configuration")
    report_lines.append(f"- Beam Width: {config.beam_width}")
    report_lines.append(f"- Max Depth: {config.max_depth}")
    report_lines.append(f"- Candidates per node: {config.n_candidates}\n")
    
    for item in problems:
        prob_text = item["problem"]
        logger.info(f"\n--- Evaluating Problem {item['id']} ---")
        
        engine = BeamSearchEngine(config=config, llm_fn=llm)
        search_result = engine.search(prob_text)
        
        synthesizer = AnswerSynthesizer(llm_fn=llm, engine=engine, top_k=2)
        synthesis = synthesizer.synthesize_full(search_result, prob_text)
        
        report_lines.append(f"### Problem {item['id']}")
        report_lines.append(f"**Question:** {prob_text}")
        report_lines.append(f"**Synthesized Answer:** `{synthesis['answer']}`")
        report_lines.append(f"**Method:** {synthesis['method']}")
        report_lines.append(f"**Best Score:** {synthesis['best_score']:.3f}")
        report_lines.append(f"**LLM Calls:** {search_result.stats.get('total_llm_calls', 0)}")
        report_lines.append(f"**Time Taken:** {search_result.stats.get('elapsed_time', 'N/A')}")
        report_lines.append("\n**Best Reasoning Path:**")
        if search_result.best_path:
            for i, step in enumerate(search_result.best_path):
                report_lines.append(f"- `[Depth {i}]`: {step.strip()}")
        else:
            report_lines.append("- No path found")
        report_lines.append("\n---\n")

    logger.info("Writing evaluation_report.md...")
    with open("evaluation_report.md", "w") as f:
        f.write("\n".join(report_lines))
        
    print("Evaluation finished! Check evaluation_report.md for details.")

if __name__ == '__main__':
    main()
