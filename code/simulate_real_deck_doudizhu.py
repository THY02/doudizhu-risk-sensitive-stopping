#!/usr/bin/env python3
"""
Real Card-Deck Dou Dizhu Engine Validation (54-Card Standard & 52-Card No-Joker Variant)
for:
  "Risk-Sensitive Optimal Stopping under Asymmetric Payoffs and Exponential Stake Multipliers:
   Analytical Thresholds, 2D Snell Envelopes, and Application to Dou Dizhu"

Implements a genuine 3-player Dou Dizhu card-play engine (1 Landlord vs. 2 Peasants)
supporting singles, pairs, trios, straights (>=5), 4-of-a-kind bombs, and Joker rockets.
Evaluates Risk-Neutral (Theorem 1) vs. CARA Optimal (Theorem 2) bomb-play policies
on real dealt hands, saving results to real_deck_validation.csv and real_deck_summary.json.
"""

import csv
import json
import math
import os
import numpy as np

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
RNG = np.random.default_rng(2026)

# Ranks: 0..12 represent 3,4,5,6,7,8,9,10,J,Q,K,A,2; 13=Small Joker, 14=Big Joker
NUM_RANKS = 15


def deal_deck(use_jokers=True):
    """Deal a real shuffled 54-card (with jokers) or 52-card (no jokers) deck."""
    cards = []
    for r in range(13):
        cards.extend([r] * 4)
    if use_jokers:
        cards.extend([13, 14])
    cards = np.array(cards, dtype=np.int32)
    RNG.shuffle(cards)
    if use_jokers:
        # Standard Dou Dizhu: Landlord 20 cards (17 + 3 kitty), Peasants 17 each
        h0 = np.bincount(cards[:20], minlength=NUM_RANKS)
        h1 = np.bincount(cards[20:37], minlength=NUM_RANKS)
        h2 = np.bincount(cards[37:54], minlength=NUM_RANKS)
    else:
        # 52-card no-joker variant: Landlord 18 cards (16 + 2 kitty), Peasants 17 each
        h0 = np.bincount(cards[:18], minlength=NUM_RANKS)
        h1 = np.bincount(cards[18:35], minlength=NUM_RANKS)
        h2 = np.bincount(cards[35:52], minlength=NUM_RANKS)
    return [h0, h1, h2]


def count_bombs(hand):
    """Count regular 4-of-a-kind bombs + rocket."""
    bombs = int(np.sum(hand[:13] == 4))
    rocket = 1 if (hand[13] == 1 and hand[14] == 1) else 0
    return bombs, rocket


def hand_strength_score(hand):
    """
    Fast structural hand-strength heuristic (higher = closer to winning):
    rewards high cards (2s, Aces, Jokers), bombs, and fewer remaining cards.
    """
    n_cards = int(np.sum(hand))
    if n_cards == 0:
        return 100.0
    bombs, rocket = count_bombs(hand)
    high_val = (
        hand[14] * 3.2
        + hand[13] * 2.6
        + hand[12] * 1.9
        + hand[11] * 1.1
        + hand[10] * 0.6
    )
    # Estimate minimum play turns (rough partition penalty)
    pairs = int(np.sum(hand[:13] == 2))
    trios = int(np.sum(hand[:13] == 3))
    singles = int(np.sum(hand[:13] == 1)) + int(hand[13] + hand[14])
    est_turns = singles + pairs + trios + bombs
    return -0.65 * n_cards - 0.55 * est_turns + high_val + 4.5 * bombs + 6.0 * rocket


def estimate_win_prob(hands, player, next_turn_player):
    """
    Logistic win-probability estimator from current 3-player real card counts.
    Player 0 is Landlord; Players 1, 2 are Peasants (team).
    """
    s0 = hand_strength_score(hands[0])
    s_peasant = max(hand_strength_score(hands[1]), hand_strength_score(hands[2])) + 0.25 * min(
        hand_strength_score(hands[1]), hand_strength_score(hands[2])
    )
    turn_bonus = 1.4 if next_turn_player == 0 else -1.4
    diff = (s0 - s_peasant + turn_bonus) * 0.22
    diff = max(-12.0, min(12.0, diff))
    p_landlord = 1.0 / (1.0 + math.exp(-diff))
    return p_landlord if player == 0 else (1.0 - p_landlord)


def get_best_nonbomb_lead(hand):
    """Select a sensible non-bomb leading play: straight >=5, trio, pair, or lowest single."""
    # Check longest straight of length >= 5 (ranks 0..11, i.e., 3..A)
    best_s = None
    run = 0
    for r in range(12):
        if hand[r] >= 1 and hand[r] < 4:
            run += 1
            if run >= 5:
                best_s = (r - run + 1, run)
        else:
            run = 0
    if best_s is not None:
        start, length = best_s
        return ("straight", start, length)

    # Trio (prefer lowest)
    for r in range(13):
        if hand[r] == 3:
            return ("trio", r, 3)

    # Pair (prefer lowest)
    for r in range(13):
        if hand[r] == 2:
            return ("pair", r, 2)

    # Single (prefer lowest)
    for r in range(15):
        if hand[r] >= 1 and (r >= 13 or hand[r] < 4):
            return ("single", r, 1)

    return None


def get_lowest_nonbomb_beat(hand, last_play):
    """Find lowest non-bomb legal response beating last_play."""
    ptype, rank, length = last_play
    if ptype == "rocket":
        return None
    if ptype == "bomb":
        return None  # Only a higher bomb/rocket beats a bomb
    if ptype == "single":
        for r in range(rank + 1, 15):
            if hand[r] >= 1 and (r >= 13 or hand[r] < 4):
                return ("single", r, 1)
    elif ptype == "pair":
        for r in range(rank + 1, 13):
            if hand[r] == 2 or hand[r] == 3:
                return ("pair", r, 2)
    elif ptype == "trio":
        for r in range(rank + 1, 13):
            if hand[r] == 3:
                return ("trio", r, 3)
    elif ptype == "straight":
        for start in range(rank + 1, 13 - length):
            if all(hand[start + k] >= 1 and hand[start + k] < 4 for k in range(length)):
                return ("straight", start, length)
    return None


def get_lowest_bomb_beat(hand, last_play):
    """Find lowest bomb or rocket that legally beats last_play (or any bomb if leading)."""
    min_rank = -1
    if last_play is not None:
        if last_play[0] == "rocket":
            return None
        if last_play[0] == "bomb":
            min_rank = last_play[1]
    for r in range(min_rank + 1, 13):
        if hand[r] == 4:
            return ("bomb", r, 4)
    if hand[13] == 1 and hand[14] == 1:
        return ("rocket", 13, 2)
    return None


def apply_play(hand, play):
    """Return a copy of hand with play removed."""
    h = hand.copy()
    ptype, rank, length = play
    if ptype == "single":
        h[rank] -= 1
    elif ptype == "pair":
        h[rank] -= 2
    elif ptype == "trio":
        h[rank] -= 3
    elif ptype == "straight":
        for k in range(length):
            h[rank + k] -= 1
    elif ptype == "bomb":
        h[rank] -= 4
    elif ptype == "rocket":
        h[13] -= 1
        h[14] -= 1
    return h


def delta_p_rn(p):
    return (1.0 - 2.0 * p) / 4.0


def delta_p_cara(p, alpha):
    if alpha <= 1e-12:
        return delta_p_rn(p)
    x = math.exp(alpha)
    return ((1.0 - p) * (x ** 3) - p) / ((x + 1.0) * (x ** 2 + 1.0))


def play_single_hand(initial_hands, policy_mode, gamma=0.5, M0=1.0):
    """
    Play one complete 3-player Dou Dizhu hand under policy_mode in:
      - 'Always-Bomb': play bomb whenever legally available (against opponent)
      - 'Theorem1-RN': play bomb iff estimated Delta p > (1 - 2p)/4
      - 'Theorem2-CARA': play bomb iff estimated Delta p > delta_p_cara(p, gamma * c_i * M_t)
    Returns dict with winner, bombs_played, landlord_bombs, peasant_bombs, landlord_payoff, peasant_payoff.
    """
    hands = [h.copy() for h in initial_hands]
    turn = 0  # Landlord leads
    last_play = None
    last_player = -1
    passes = 0
    n_bombs = 0
    landlord_bombs = 0
    peasant_bombs = 0
    bomb_opps = [0, 0]  # [landlord_opps, peasant_opps]

    for _step in range(250):
        hand = hands[turn]
        is_lead = (last_play is None) or (last_player == turn) or (passes >= 2)
        if is_lead:
            last_play = None
            passes = 0

        # Non-bomb legal move
        nonbomb = get_best_nonbomb_lead(hand) if is_lead else get_lowest_nonbomb_beat(hand, last_play)
        bomb_move = get_lowest_bomb_beat(hand, last_play)

        # Do not bomb teammate's lead unless last cards
        teammate_leading = (not is_lead) and (turn in (1, 2)) and (last_player in (1, 2))
        if teammate_leading and int(np.sum(hand)) > 4:
            bomb_move = None

        chosen = None
        if bomb_move is not None:
            # If bombing immediately wins the game (empties hand), always take it if nonbomb doesn't
            if int(np.sum(apply_play(hand, bomb_move))) == 0:
                chosen = bomb_move
            elif nonbomb is None and is_lead:
                # Only bombs left in hand when leading
                chosen = bomb_move
            else:
                # Genuine bomb-stopping decision node!
                side_idx = 0 if turn == 0 else 1
                bomb_opps[side_idx] += 1
                c_i = 2.0 if turn == 0 else 1.0
                M_t = M0 * (2.0 ** n_bombs)
                alpha_i = gamma * c_i * M_t

                # Estimate p_t (if not bombing) vs p_t' (if bombing)
                hands_hold = [h.copy() for h in hands]
                if nonbomb is not None:
                    hands_hold[turn] = apply_play(hand, nonbomb)
                    next_h = (turn + 1) % 3
                else:
                    next_h = (turn + 1) % 3
                p_hold = estimate_win_prob(hands_hold, turn, next_h)

                hands_bomb = [h.copy() for h in hands]
                hands_bomb[turn] = apply_play(hand, bomb_move)
                # Bomb generally seizes lead/control
                p_bomb = estimate_win_prob(hands_bomb, turn, turn)
                dp = p_bomb - p_hold

                if policy_mode == "Always-Bomb":
                    use_bomb = True
                elif policy_mode == "Theorem1-RN":
                    use_bomb = dp > delta_p_rn(p_hold)
                elif policy_mode == "Theorem2-CARA":
                    use_bomb = dp > delta_p_cara(p_hold, alpha_i)
                else:
                    use_bomb = False

                chosen = bomb_move if use_bomb else nonbomb
        else:
            chosen = nonbomb

        if chosen is None:
            passes += 1
        else:
            hands[turn] = apply_play(hand, chosen)
            last_play = chosen
            last_player = turn
            passes = 0
            if chosen[0] in ("bomb", "rocket"):
                n_bombs += 1
                if turn == 0:
                    landlord_bombs += 1
                else:
                    peasant_bombs += 1

            if int(np.sum(hands[turn])) == 0:
                winner = 0 if turn == 0 else 1  # 0=Landlord, 1=Peasants
                mult = M0 * (2.0 ** min(n_bombs, 6))  # cap at 64x to avoid overflow in exp(-gamma*w)
                l_pay = (2.0 * mult) if winner == 0 else (-2.0 * mult)
                p_pay = (-1.0 * mult) if winner == 0 else (1.0 * mult)
                return {
                    "winner": winner,
                    "n_bombs": n_bombs,
                    "landlord_bombs": landlord_bombs,
                    "peasant_bombs": peasant_bombs,
                    "landlord_opps": bomb_opps[0],
                    "peasant_opps": bomb_opps[1],
                    "landlord_payoff": l_pay,
                    "peasant_payoff": p_pay,
                }

        turn = (turn + 1) % 3

    # Fallback (should rarely happen)
    return {
        "winner": 1,
        "n_bombs": n_bombs,
        "landlord_bombs": landlord_bombs,
        "peasant_bombs": peasant_bombs,
        "landlord_opps": bomb_opps[0],
        "peasant_opps": bomb_opps[1],
        "landlord_payoff": -2.0 * M0,
        "peasant_payoff": 1.0 * M0,
    }


def certainty_equivalent(payoffs, gamma):
    scaled = -gamma * payoffs
    m = np.max(scaled)
    return float(-(m + np.log(np.mean(np.exp(scaled - m)))) / gamma)


def cvar_5pct(payoffs):
    k = max(1, int(0.05 * len(payoffs)))
    return float(np.mean(np.sort(payoffs)[:k]))


def evaluate_variant(deck_name, use_jokers, n_deals=5000, gamma=0.25, M0=1.0):
    # Pre-deal common hands so all policies play identical shuffled decks
    deals = [deal_deck(use_jokers=use_jokers) for _ in range(n_deals)]

    # Deck bomb statistics
    l_init_bombs = np.mean([sum(count_bombs(d[0])) for d in deals])
    p_init_bombs = np.mean([sum(count_bombs(d[1])) + sum(count_bombs(d[2])) for d in deals])
    any_bomb_rate = np.mean([
        1 if (sum(count_bombs(d[0])) + sum(count_bombs(d[1])) + sum(count_bombs(d[2]))) > 0 else 0
        for d in deals
    ])

    rows = []
    for pol in ["Always-Bomb", "Theorem1-RN", "Theorem2-CARA"]:
        res = [play_single_hand(d, pol, gamma=gamma, M0=M0) for d in deals]
        l_pay = np.array([r["landlord_payoff"] for r in res], dtype=float)
        p_pay = np.array([r["peasant_payoff"] for r in res], dtype=float)
        l_win = float(np.mean([1 if r["winner"] == 0 else 0 for r in res]))
        avg_bombs = float(np.mean([r["n_bombs"] for r in res]))
        l_bomb_per_hand = float(np.mean([r["landlord_bombs"] for r in res]))
        p_bomb_per_hand = float(np.mean([r["peasant_bombs"] for r in res]))
        l_opps = sum(r["landlord_opps"] for r in res)
        p_opps = sum(r["peasant_opps"] for r in res)
        l_trig = sum(r["landlord_bombs"] for r in res) / max(1, l_opps)
        p_trig = sum(r["peasant_bombs"] for r in res) / max(1, p_opps)

        rows.append({
            "deck": deck_name,
            "n_deals": n_deals,
            "gamma": gamma,
            "policy": pol,
            "landlord_win_rate": round(l_win, 4),
            "avg_bombs_per_hand": round(avg_bombs, 4),
            "landlord_bombs_per_hand": round(l_bomb_per_hand, 4),
            "peasant_bombs_per_hand": round(p_bomb_per_hand, 4),
            "landlord_trigger_rate": round(l_trig, 4),
            "peasant_trigger_rate": round(p_trig, 4),
            "landlord_mean": round(float(np.mean(l_pay)), 4),
            "landlord_ce": round(certainty_equivalent(l_pay, gamma), 4),
            "landlord_cvar5": round(cvar_5pct(l_pay), 4),
            "peasant_mean": round(float(np.mean(p_pay)), 4),
            "peasant_ce": round(certainty_equivalent(p_pay, gamma), 4),
            "peasant_cvar5": round(cvar_5pct(p_pay), 4),
        })

    meta = {
        "deck": deck_name,
        "n_deals": n_deals,
        "avg_initial_landlord_bombs": round(float(l_init_bombs), 4),
        "avg_initial_peasants_bombs": round(float(p_init_bombs), 4),
        "hands_with_any_bomb_rate": round(float(any_bomb_rate), 4),
    }
    return meta, rows


def main():
    meta_52, rows_52 = evaluate_variant("52-Card (No Jokers)", use_jokers=False, n_deals=5000, gamma=0.25)
    meta_54, rows_54 = evaluate_variant("54-Card (Standard)", use_jokers=True, n_deals=5000, gamma=0.25)

    all_rows = rows_52 + rows_54
    csv_path = os.path.join(OUT_DIR, "real_deck_validation.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {"deck_stats": [meta_52, meta_54], "results": all_rows}
    with open(os.path.join(OUT_DIR, "real_deck_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
