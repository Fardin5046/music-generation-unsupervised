"""
Task 4: Reinforcement Learning for Human Preference Tuning (RLHF)
- Uses a simulated reward function based on musical quality metrics
- REINFORCE policy gradient to optimize the Transformer generator
- Compares before vs after RL tuning
"""
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.config import (RLHF_ITERATIONS, RLHF_SAMPLES_PER_ITER, RLHF_LEARNING_RATE,
                         RLHF_NUM_SAMPLES, VOCAB_SIZE, TF_GEN_LENGTH,
                         PLOTS_DIR, GENERATED_MIDI_DIR, OUTPUT_DIR)
from src.models.transformer import MusicTransformer, compute_perplexity
from src.generation.midi_export import tokens_to_midi


def compute_reward(token_sequence):
    """
    Simulated Human Reward Function: r = HumanScore(X_gen)
    
    Evaluates musical quality based on:
    1. Pitch diversity (variety of notes used)
    2. Rhythm regularity (not too random, not too repetitive)
    3. Melodic smoothness (small pitch intervals preferred)
    4. Reasonable pitch range (avoid extreme pitches)
    
    Returns a score in [0, 5] to simulate human listening scores.
    """
    tokens = token_sequence.detach().cpu().numpy()
    
    # Filter out padding/special tokens
    active = tokens[tokens > 0]
    if len(active) < 10:
        return 0.5  # Very poor - too few notes
    
    # 1. Pitch diversity score (0-1): variety of unique pitches
    unique_pitches = len(set(active.tolist()))
    diversity = min(unique_pitches / 20.0, 1.0)
    
    # 2. Repetition penalty (0-1): penalize too much repetition
    # Count consecutive repeated notes
    repeats = sum(1 for i in range(1, len(active)) if active[i] == active[i-1])
    repeat_ratio = repeats / len(active)
    non_repetition = max(0, 1.0 - repeat_ratio * 2)
    
    # 3. Melodic smoothness (0-1): prefer small intervals
    intervals = np.abs(np.diff(active.astype(float)))
    avg_interval = np.mean(intervals) if len(intervals) > 0 else 12
    smoothness = max(0, 1.0 - avg_interval / 24.0)
    
    # 4. Pitch range score (0-1): prefer musical range (C2-C6 ≈ 36-84)
    pitch_range = (active >= 36) & (active <= 84)
    range_score = np.mean(pitch_range)
    
    # 5. Pattern presence (0-1): reward musical patterns
    # Check for repeated 2-note patterns
    pairs = [(active[i], active[i+1]) for i in range(len(active)-1)]
    unique_pairs = len(set(pairs))
    pattern_score = min(unique_pairs / max(len(pairs) * 0.3, 1), 1.0)
    
    # Weighted combination -> scale to [1, 5]
    raw_score = (
        0.20 * diversity +
        0.20 * non_repetition +
        0.25 * smoothness +
        0.20 * range_score +
        0.15 * pattern_score
    )
    
    # Scale to human listening score [1, 5]
    human_score = 1.0 + 4.0 * raw_score
    return human_score


def train_rlhf():
    """
    RLHF Training Loop:
    1. Generate music samples from policy p_theta(X)
    2. Compute reward r = HumanScore(X_gen)
    3. Policy gradient: nabla_theta J = E[r * nabla_theta log p_theta(X)]
    4. Update: theta <- theta + eta * nabla_theta J
    """
    print("=" * 60)
    print("TASK 4: Reinforcement Learning for Human Preference Tuning")
    print("=" * 60)
    
    # Load pretrained Transformer
    model_path = os.path.join(OUTPUT_DIR, "transformer_model.pt")
    model = MusicTransformer(vocab_size=VOCAB_SIZE)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, weights_only=True))
        print("Loaded pretrained Transformer model")
    else:
        print("WARNING: No pretrained model found. Training from scratch.")
    
    # ── Evaluate BEFORE RLHF ──
    print("\n--- Evaluating BEFORE RLHF ---")
    before_rewards = evaluate_model(model, num_samples=10)
    avg_before = np.mean(before_rewards)
    print(f"Average reward BEFORE RLHF: {avg_before:.3f}")
    
    # Generate pre-RLHF samples
    for i in range(5):
        start = torch.randint(30, 90, (1, 3))
        gen = model.generate(start_tokens=start, max_length=TF_GEN_LENGTH,
                             temperature=0.8, top_k=20)
        tokens = gen[0].detach().numpy()
        midi_path = os.path.join(GENERATED_MIDI_DIR, f"rlhf_before_{i+1}.mid")
        tokens_to_midi(tokens, midi_path)
    
    # ── RLHF Training ──
    optimizer = torch.optim.Adam(model.parameters(), lr=RLHF_LEARNING_RATE)
    
    iteration_rewards = []
    all_rewards = []
    
    for iteration in range(RLHF_ITERATIONS):
        model.train()
        total_reward = 0.0
        total_loss = 0.0
        
        for s in range(RLHF_SAMPLES_PER_ITER):
            # Generate sample using current policy
            start = torch.randint(30, 90, (1, 3))
            
            # Forward pass with gradients
            seq_length = min(TF_GEN_LENGTH, 100)  # Shorter for RLHF training
            current = start.clone()
            log_probs = []
            
            model.train()
            for t in range(seq_length - current.size(1)):
                logits = model(current)
                next_logits = logits[:, -1, :] / 0.8
                probs = F.softmax(next_logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                next_token = dist.sample()
                log_prob = dist.log_prob(next_token)
                log_probs.append(log_prob)
                current = torch.cat([current, next_token.unsqueeze(1)], dim=1)
            
            # Compute reward
            reward = compute_reward(current[0])
            total_reward += reward
            
            # REINFORCE: loss = -r * sum(log_prob)
            if log_probs:
                log_prob_sum = torch.stack(log_probs).sum()
                # Baseline subtraction for variance reduction
                baseline = avg_before
                advantage = reward - baseline
                loss = -advantage * log_prob_sum
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                optimizer.step()
                
                total_loss += loss.item()
        
        avg_reward = total_reward / RLHF_SAMPLES_PER_ITER
        iteration_rewards.append(avg_reward)
        all_rewards.append(total_reward)
        
        print(f"Iteration [{iteration+1}/{RLHF_ITERATIONS}] "
              f"Avg Reward: {avg_reward:.3f} | Loss: {total_loss/RLHF_SAMPLES_PER_ITER:.4f}")
    
    # ── Evaluate AFTER RLHF ──
    print("\n--- Evaluating AFTER RLHF ---")
    after_rewards = evaluate_model(model, num_samples=10)
    avg_after = np.mean(after_rewards)
    print(f"Average reward AFTER RLHF: {avg_after:.3f}")
    
    # Save RLHF model
    rlhf_model_path = os.path.join(OUTPUT_DIR, "rlhf_model.pt")
    torch.save(model.state_dict(), rlhf_model_path)
    print(f"RLHF model saved to {rlhf_model_path}")
    
    # Generate post-RLHF samples
    model.eval()
    for i in range(RLHF_NUM_SAMPLES):
        start = torch.randint(30, 90, (1, 3))
        gen = model.generate(start_tokens=start, max_length=TF_GEN_LENGTH,
                             temperature=0.8, top_k=20)
        tokens = gen[0].detach().numpy()
        midi_path = os.path.join(GENERATED_MIDI_DIR, f"rlhf_after_{i+1}.mid")
        tokens_to_midi(tokens, midi_path)
        print(f"  Generated: {midi_path}")
    
    # Plot results
    plot_rlhf_results(iteration_rewards, before_rewards, after_rewards, avg_before, avg_after)
    
    return model, iteration_rewards, avg_before, avg_after


def evaluate_model(model, num_samples=10):
    """Evaluate model by generating samples and computing rewards."""
    model.eval()
    rewards = []
    with torch.no_grad():
        for _ in range(num_samples):
            start = torch.randint(30, 90, (1, 3))
            gen = model.generate(start_tokens=start, max_length=TF_GEN_LENGTH,
                                 temperature=0.8, top_k=20)
            r = compute_reward(gen[0])
            rewards.append(r)
    return rewards


def plot_rlhf_results(iteration_rewards, before_rewards, after_rewards, avg_before, avg_after):
    """Plot RLHF training progress and before/after comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Reward over iterations
    ax1.plot(range(1, len(iteration_rewards)+1), iteration_rewards, 
             color='#4CAF50', linewidth=2, marker='o')
    ax1.axhline(y=avg_before, color='#FF5722', linestyle='--', label=f'Pre-RLHF: {avg_before:.2f}')
    ax1.set_title('RLHF Training - Reward Progress', fontsize=13)
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Average Reward')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Before vs After comparison
    categories = ['Before RLHF', 'After RLHF']
    means = [avg_before, avg_after]
    colors = ['#FF5722', '#4CAF50']
    bars = ax2.bar(categories, means, color=colors, width=0.5, edgecolor='black')
    ax2.set_title('RLHF: Before vs After', fontsize=13)
    ax2.set_ylabel('Average Human Score (1-5)')
    ax2.set_ylim(0, 5.5)
    for bar, val in zip(bars, means):
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                f'{val:.2f}', ha='center', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    save_path = os.path.join(PLOTS_DIR, "rlhf_results.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"RLHF results saved to {save_path}")


if __name__ == "__main__":
    train_rlhf()
