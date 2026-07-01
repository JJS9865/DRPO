"""
Phase C online experiment entry point.

Example (DRPO full method):
    python main.py --env Hopper-v5 --actor_update drpo --seed 0

Example (norm-matched isotropic baseline for comparison):
    python main.py --env Hopper-v5 --actor_update norm_matched --seed 0

Example (standard TD3+N without geometry):
    python main.py --env Hopper-v5 --actor_update td3n --seed 0
"""

import numpy as np
import torch
import gymnasium as gym
import argparse
import os
import sys
import csv

import utils
import TD3_N


def eval_policy(policy, env_name, seed, eval_episodes=10):
    eval_env = gym.make(env_name)
    avg_reward = 0.0
    for episode in range(eval_episodes):
        if episode == 0:
            state, _ = eval_env.reset(seed=seed + 100)
        else:
            state, _ = eval_env.reset()
        done = False
        while not done:
            action = policy.select_action(np.array(state))
            state, reward, terminated, truncated, _ = eval_env.step(action)
            done = terminated or truncated
            avg_reward += reward
    avg_reward /= eval_episodes
    print(f"Evaluation over {eval_episodes} episodes: {avg_reward:.3f}")
    return avg_reward


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Environment
    parser.add_argument("--env", default="HalfCheetah-v5")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--start_timesteps", default=25_000, type=int)
    parser.add_argument("--eval_freq", default=5_000, type=int)
    parser.add_argument("--max_timesteps", default=1_000_000, type=int)
    parser.add_argument("--expl_noise", default=0.1, type=float)
    parser.add_argument("--batch_size", default=256, type=int)
    parser.add_argument("--save_model", action="store_true")
    parser.add_argument("--load_model", default="")

    # TD3 hyperparams
    parser.add_argument("--discount", default=0.99, type=float)
    parser.add_argument("--tau", default=0.005, type=float)
    parser.add_argument("--policy_noise", default=0.2, type=float)
    parser.add_argument("--noise_clip", default=0.5, type=float)
    parser.add_argument("--policy_freq", default=2, type=int)

    # Ensemble
    parser.add_argument("--N", default=10, type=int, help="Number of critics")
    parser.add_argument("--p_bootstrap", default=0.8, type=float)

    # Actor update variant
    parser.add_argument(
        "--actor_update",
        default="drpo",
        choices=["drpo", "norm_matched", "mean_iso", "td3n"],
        help=(
            "drpo: full DRPO geometry | "
            "norm_matched: same norm as drpo but µ direction (Variant 6) | "
            "mean_iso: gate+scale with µ direction (Variant 2) | "
            "td3n: standard TD3+N actor loss"
        ),
    )

    # DRPO geometry params
    parser.add_argument("--eta", default=0.1, type=float, help="Dimensionless step size")
    parser.add_argument("--rho", default=0.5, type=float, help="Percentile gate threshold")
    parser.add_argument("--lambda_rel", default=0.1, type=float)
    parser.add_argument("--eps_q", default=0.01, type=float)
    parser.add_argument("--tau_collapse", default=0.05, type=float)
    parser.add_argument("--min_ema_steps", default=1000, type=int)
    parser.add_argument("--ema_decay", default=0.99, type=float)
    parser.add_argument("--jitter", default=1e-8, type=float)

    args = parser.parse_args()

    file_name = f"TD3N_{args.actor_update}_{args.env}_N{args.N}_seed{args.seed}"

    os.makedirs("./logs", exist_ok=True)
    os.makedirs("./results", exist_ok=True)
    if args.save_model:
        os.makedirs("./models", exist_ok=True)

    log_file = open(f"./logs/{file_name}.log", "a", buffering=1)
    sys.stdout = log_file
    sys.stderr = log_file

    print("---------------------------------------")
    print(
        f"Actor: {args.actor_update}, Env: {args.env}, N: {args.N}, "
        f"eta: {args.eta}, rho: {args.rho}, Seed: {args.seed}"
    )
    print("---------------------------------------")

    env = gym.make(args.env)
    env.action_space.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    policy = TD3_N.TD3_N(
        state_dim=state_dim,
        action_dim=action_dim,
        max_action=max_action,
        N=args.N,
        discount=args.discount,
        tau=args.tau,
        policy_noise=args.policy_noise * max_action,
        noise_clip=args.noise_clip * max_action,
        policy_freq=args.policy_freq,
        actor_update=args.actor_update,
        lambda_rel=args.lambda_rel,
        eps_q=args.eps_q,
        tau_collapse=args.tau_collapse,
        min_ema_steps=args.min_ema_steps,
        rho=args.rho,
        eta=args.eta,
        jitter=args.jitter,
        ema_decay=args.ema_decay,
        p_bootstrap=args.p_bootstrap,
    )

    if args.load_model:
        policy_file = file_name if args.load_model == "default" else args.load_model
        policy.load(f"./models/{policy_file}")

    replay_buffer = utils.ReplayBuffer(state_dim, action_dim)

    # CSV writers
    eval_csv = open(f"./results/{file_name}_eval.csv", "w", newline="")
    eval_writer = csv.writer(eval_csv)
    eval_writer.writerow(["timestep", "avg_reward"])

    train_csv = open(f"./results/{file_name}_train.csv", "w", newline="")
    train_writer = None  # initialized on first train log

    evaluations = [eval_policy(policy, args.env, args.seed)]
    eval_writer.writerow([0, evaluations[-1]])
    eval_csv.flush()

    state, _ = env.reset(seed=args.seed)
    done = False
    episode_reward = 0
    episode_timesteps = 0
    episode_num = 0

    for t in range(int(args.max_timesteps)):
        episode_timesteps += 1

        if t < args.start_timesteps:
            action = env.action_space.sample()
        else:
            action = (
                policy.select_action(np.array(state))
                + np.random.normal(0, max_action * args.expl_noise, size=action_dim)
            ).clip(-max_action, max_action)

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        replay_buffer.add(state, action, next_state, reward, float(terminated))
        state = next_state
        episode_reward += reward

        if t >= args.start_timesteps:
            train_log = policy.train(replay_buffer, args.batch_size)

            # Initialize CSV header on first train log
            if train_writer is None and train_log:
                header = ["timestep"] + sorted(train_log.keys())
                train_writer = csv.DictWriter(train_csv, fieldnames=header)
                train_writer.writeheader()

            if train_writer is not None and "actor_loss" in train_log:
                row = {"timestep": t + 1}
                row.update(train_log)
                train_writer.writerow(row)

        if done:
            print(
                f"Total T: {t+1} Episode Num: {episode_num+1} "
                f"Episode T: {episode_timesteps} Reward: {episode_reward:.3f}"
            )
            state, _ = env.reset()
            done = False
            episode_reward = 0
            episode_timesteps = 0
            episode_num += 1

        if (t + 1) % args.eval_freq == 0:
            avg_reward = eval_policy(policy, args.env, args.seed)
            evaluations.append(avg_reward)
            eval_writer.writerow([t + 1, avg_reward])
            eval_csv.flush()
            if train_csv:
                train_csv.flush()
            if args.save_model:
                policy.save(f"./models/{file_name}")

    eval_csv.close()
    train_csv.close()
