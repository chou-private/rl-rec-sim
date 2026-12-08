"""Policy observations deliberately exclude latent ratings and low-rating streaks."""
import numpy as np


class Session:
    def __init__(self, probabilities, table, embeddings, user, rng, reward='raw', k=2, tau=2, horizon=30):
        if reward not in ('raw', 'centered') or k < 1 or not 1 <= tau <= 5 or not 1 <= horizon <= probabilities.shape[1]:
            raise ValueError('Invalid session configuration')
        self.p, self.table, self.emb, self.user, self.rng = probabilities, table, embeddings, user, rng
        self.reward_mode, self.k, self.tau, self.horizon = reward, k, tau, horizon
        self.actions, self.observed, self.flags, self.ratings, self.rewards = [], [], [], [], []
        self.streak, self.done = 0, False

    def state(self):
        # Ordered, left-padded history retains the association between item, rating and flag.
        width = self.emb['item'].shape[1] + 2
        hist = np.zeros((3, width), np.float32)
        for j, (a, r, o) in enumerate(zip(self.actions[-3:], self.observed[-3:], self.flags[-3:])):
            hist[3-min(3,len(self.actions))+j] = np.r_[self.emb['item'][a], r, o]
        return np.r_[self.emb['user'][self.user], hist.ravel()].astype(np.float32)

    def mask(self):
        mask = np.ones(self.p.shape[1], bool)
        mask[self.actions] = False
        return mask

    def step(self, action):
        if self.done or not 0 <= action < self.p.shape[1] or not self.mask()[action]:
            raise ValueError('Terminal session or repeated action')
        draw, gate = self.rng.random(2)
        cdf = np.cumsum(self.p[self.user, action], dtype=np.float64)
        cdf[-1] = 1.
        rating = int(np.searchsorted(cdf, draw, side='right'))+1
        seen = int(gate < self.table[self.user, rating-1])
        reward = float(seen*(rating if self.reward_mode == 'raw' else rating-3))
        self.streak = self.streak+1 if rating <= self.tau else 0
        self.actions.append(int(action)); self.flags.append(seen)
        self.observed.append(rating if seen else 0)
        self.ratings.append(rating); self.rewards.append(reward)
        self.done = self.streak >= self.k or len(self.actions) >= self.horizon or not self.mask().any()
        return reward, self.done

    def result(self):
        low_exit = self.streak >= self.k
        return dict(actions=self.actions.copy(), ratings=self.ratings.copy(), flags=self.flags.copy(),
                    steps=len(self.actions), feedback=sum(self.flags), reward=sum(self.rewards),
                    true_total=sum(self.ratings), low_exit=int(low_exit),
                    silent_exit=int(low_exit and not any(self.flags[-self.k:])),
                    high_feedback_hits=int(sum(self.table[self.user,r-1]>=.5 for r in self.ratings)))


def summarize(rows, n_items):
    if not rows:
        return {'users':0}
    steps = sum(r['steps'] for r in rows)
    low_exits = sum(r['low_exit'] for r in rows)
    silent = sum(r['silent_exit'] for r in rows)
    mean = lambda key: float(np.mean([r[key] for r in rows]))
    ratings = np.bincount([s for r in rows for s in r['ratings']], minlength=6)[1:]
    return dict(users=len({r.get('user_id', i) for i,r in enumerate(rows)}), episodes=len(rows), mean_steps=mean('steps'), mean_return=mean('reward'),
                mean_true_total=mean('true_total'), true_rating_per_step=sum(r['true_total'] for r in rows)/steps,
                feedback_rate=sum(r['feedback'] for r in rows)/steps, low_exit_rate=low_exits/len(rows),
                silent_exit_rate=silent/len(rows), silent_given_low_exit=silent/low_exits if low_exits else None,
                high_feedback_share=sum(r['high_feedback_hits'] for r in rows)/steps,
                rating_distribution=(ratings/steps).tolist(),
                coverage=len({a for r in rows for a in r['actions']})/n_items,
                first_concentration=float(np.bincount([r['actions'][0] for r in rows]).max()/len(rows)))
