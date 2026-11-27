import logging
import time
import numpy as np
import torch
import networkx as nx
from sklearn.metrics import f1_score

from exp.exp_GIF import ExpGraphInfluenceFunction

class ExpUnlearnEffect(ExpGraphInfluenceFunction):
    def __init__(self, args):
        self.multi_feat = []
        self.multi_sp   = []
        self.multi_emb  = []
        self.multi_y    = []
        self.multi_y_sp = []

        super().__init__(args)

        self._analyze_multi_run()

    def _test_eval_arrays(self, posterior):
        # posterior: [num_test, num_classes]
        y_true = self.data.y[self.data.test_mask].cpu().numpy()
        y_pred = posterior.argmax(axis=1)
        correct = np.array(y_pred == y_true).astype(np.int32)
        return y_true, y_pred, correct

    def evaluate(self, run):
        """
        Do the normal overall F1 (via parent code path),
        but also cache per-test posterior BEFORE unlearning.
        """
        self.logger.info('[ExpUnlearnEffect] baseline evaluation (before unlearning)')
        start = time.time()
        posterior = self.target_model.posterior()
        test_f1 = super().evaluate(run)  # uses same posterior internally for F1/logging

        # cache per-test probabilities for later delta analysis
        self.posterior_before = posterior.detach().cpu().numpy()
        y_true, y_pred, correct = self._test_eval_arrays(self.posterior_before)
        assert test_f1 == f1_score(y_true, y_pred, average='micro'), "Sanity check failed"
        self.correct_before = correct
        self.logger.info(f"[ExpUnlearnEffect] Baseline test acc = {correct.mean():.4f} (stored per-node correctness)")
        self.logger.info(f"[ExpUnlearnEffect] Baseline evaluation took {time.time()-start:.3f}s")
        return test_f1

    def gif_approxi(self, res_tuple):
        """
        Run the standard GIF update; also compute per-test posterior AFTER unlearning
        and analyze relation with similarity metrics (feature / path / embedding).
        """
        t0 = time.time()
        iteration, damp, scale = self.args['iteration'], self.args['damp'], self.args['scale']

        if self.args["method"] in ["GIF", "CEU"]:
            v = tuple(g1 - g2 for g1, g2 in zip(res_tuple[1], res_tuple[2]))
        elif self.args["method"] == "IF":
            v = res_tuple[1]
        else:
            raise NotImplementedError

        h_estimate = tuple(g1 - g2 for g1, g2 in zip(res_tuple[1], res_tuple[2]))
        model_params = [p for p in self.target_model.model.parameters() if p.requires_grad]

        for _ in range(iteration):
            hv = self.hvps(res_tuple[0], model_params, h_estimate)
            with torch.no_grad():
                h_estimate = [ v1 + (1-damp)*h1 - hv1/scale for v1, h1, hv1 in zip(v, h_estimate, hv) ]

        params_change = [h / scale for h in h_estimate]
        params_esti   = [p + dp for p, dp in zip(model_params, params_change)]

        # Overall F1 using your existing helper
        test_F1 = self.target_model.evaluate_unlearn_F1(params_esti)

        # ---- AFTER: per-test posterior ----
        if self.args['target_model'] in ['GCN', 'SGC']:
            out = self.target_model.model.forward_once_unlearn(
                self.data, self.target_model.edge_weight_unlearn
            )
        else:
            out = self.target_model.model.forward_once_unlearn(self.data)

        out = out.detach().cpu().numpy()
        y_true = self.data.y[self.data.test_mask].cpu().numpy()
        y_pred = out[self.data.test_mask.cpu()].argmax(axis=1)

        test_f1 = f1_score(y_true, y_pred, average='micro')
        assert test_F1 == test_f1, "sanity check failed"
        
        correct_after = np.array(y_pred == y_true).astype(np.int32)
        
        self.correct_after = correct_after

        # ---- quick summary of damage ----
        drop = self.correct_before - self.correct_after
        self.logger.info(f"[ExpUnlearnEffect] Test acc after = {correct_after.mean():.4f}, "
                         f"Δacc = {(correct_after.mean()-self.correct_before.mean()):+.4f}, "
                         f"#flipped(worse) = {int((drop>0).sum())}")


        self._compute_metrics(drop)

        return time.time() - t0, test_F1

    # ---- analysis block: similarity vs. performance drop ----
    def _compute_metrics(self, drop):
        """
        For test nodes, compute:
          (1) feature cosine sim to deleted set (max over deleted nodes)
          (2) shortest-path distance to deleted set (min distance)
          (3) embedding cosine sim to deleted set (max over deleted nodes)
        Then log correlations with 'drop' (1 if got worse, else 0/−1).
        """
        self.logger.info("[ExpUnlearnEffect] Analyzing relations (feature/path/embedding) vs performance drop")

        test_mask_np = self.data.test_mask.cpu().numpy()
        test_ids = np.where(test_mask_np)[0]
        if self.args["unlearn_task"] == 'node':
            deleted = self.deleted_nodes
        elif self.args["unlearn_task"] == 'edge':
            deleted = self.edge_unlearn_affected_nodes

        # (1) feature similarity (cosine)
        X = self.data.x.cpu().numpy()
        Xd = X[deleted]
        Xt = X[test_ids]
        # normalize rows (avoid div by zero)
        def _row_norm(mat):
            n = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
            return mat / n
        Xt_n = _row_norm(Xt); Xd_n = _row_norm(Xd)
        feat_sim = Xt_n @ Xd_n.T     # [|T|, |D|]
        feat_sim_avg = feat_sim.max(axis=1) if feat_sim.size else np.zeros(len(test_ids))

        # (2) graph shortest-path distance (undirected)
        ei = self.data.edge_index.cpu().numpy()
        G = nx.Graph()
        G.add_nodes_from(range(self.data.num_nodes))
        G.add_edges_from(zip(ei[0], ei[1]))
        # compute min distance to deleted set for each test node
        # fast: multi-source BFS per component
        dist = np.full(self.data.num_nodes, np.inf)
        from collections import deque
        dq = deque()
        for u in deleted:
            dist[u] = 0
            dq.append(u)
        while dq:
            u = dq.popleft()
            du = dist[u]
            for v in G.neighbors(u):
                if dist[v] == np.inf:
                    dist[v] = du + 1
                    dq.append(v)
        sp_min = dist[test_ids]
        sp_min[np.isinf(sp_min)] = 1e9  # unreachable
        sp_min_valid_indices = sp_min < 1e9

        # (3) embedding similarity (requires node embeddings)
        H = self.target_model.generate_embeddings().detach().numpy()
        
        Hd = H[deleted]; Ht = H[test_ids]
        Hd_n = _row_norm(Hd); Ht_n = _row_norm(Ht)
        emb_sim = Ht_n @ Hd_n.T
        emb_sim_avg = emb_sim.max(axis=1) if emb_sim.size else np.zeros(len(test_ids))

        # correlate with drop (we care about worse cases: drop>0)
        y = np.array(drop > 0)
        y_sp = y[sp_min_valid_indices]
        
        self.multi_feat.append(feat_sim_avg)
        self.multi_sp.append(sp_min[sp_min_valid_indices])
        self.multi_emb.append(emb_sim_avg)
        self.multi_y.append(y)
        self.multi_y_sp.append(y_sp)


    def _analyze_multi_run(self):
        feat_sim_avg = np.concatenate(self.multi_feat, axis=0)
        sp_min = np.concatenate(self.multi_sp, axis=0)
        emb_sim_avg = np.concatenate(self.multi_emb, axis=0)
        y = np.concatenate(self.multi_y, axis=0)
        y_sp = np.concatenate(self.multi_y_sp, axis=0)

        def corr(a, b):
            if a.std() < 1e-12 or b.std() < 1e-12:
                return 0.0
            return float(np.corrcoef(a, b)[0,1])

        c_feat = corr(feat_sim_avg, y)
        c_sp   = corr(sp_min, y_sp) 
        c_emb  = corr(emb_sim_avg, y)

        # simple quantiles for y=1 group vs y=0
        def q(x, mask):
            if mask.sum()==0: return (0,0,0)
            xs = x[mask.astype(bool)]
            return (np.quantile(xs, 0.25), np.quantile(xs, 0.5), np.quantile(xs, 0.75))

        q_feat_bad = q(feat_sim_avg, y==1)
        q_feat_ok  = q(feat_sim_avg, y==0)
        q_emb_bad  = q(emb_sim_avg,  y==1)
        q_emb_ok   = q(emb_sim_avg,  y==0)
        q_sp_bad   = q(sp_min, y_sp==1)
        q_sp_ok    = q(sp_min, y_sp==0)

        try:
            self._plot_worse_ok_distributions(
                feat_sim_avg, sp_min, emb_sim_avg, y, y_sp,
                tag=f"{self.args.get('dataset_name','')}_{self.args.get('target_model','')}"
            )
        except Exception as e:
            self.logger.warning(f"[ExpUnlearnEffect] Plotting failed: {e}")
        

        self.logger.info(f"[ExpUnlearnEffect] Corr(y=worse, feature_sim_avg)  = {c_feat:+.3f}")
        self.logger.info(f"[ExpUnlearnEffect] Corr(y=worse, shortest_path)   = {c_sp:+.3f}")
        self.logger.info(f"[ExpUnlearnEffect] Corr(y=worse, embedding_sim_avg)= {c_emb:+.3f}")

        self.logger.info(f"[ExpUnlearnEffect] Feature sim Qs (worse vs ok): {q_feat_bad} vs {q_feat_ok}")
        self.logger.info(f"[ExpUnlearnEffect] Emb sim    Qs (worse vs ok):  {q_emb_bad} vs {q_emb_ok}")
        self.logger.info(f"[ExpUnlearnEffect] SPath min  Qs (worse vs ok):  {q_sp_bad} vs {q_sp_ok}")


    def _plot_worse_ok_distributions(self, feat, sp, emb, y_worse, y_worse_part, 
                                     tag="", combine=True):
        """
        Saves either:
          - three separate figures (default, good for papers), OR
          - one combined row of 3 subplots (if combine=True, good for quick sharing).
        """
        import matplotlib.pyplot as plt
        import os, logging
        import seaborn as sns
        logging.getLogger("matplotlib").setLevel(logging.WARNING)

        outdir = getattr(self, 'outdir', 'unlearn_effect_figs')
        os.makedirs(outdir, exist_ok=True)

        plt.rcParams.update({
            "font.size": 18,
            "axes.titlesize": 20,
            "axes.labelsize": 18,
            "legend.fontsize": 14,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14
        })

        def _one_plot(ax, values, y_worse, name, bins=5, kde_bw=None, discrete=False):
            m_bad = (y_worse == 1)
            m_ok  = (y_worse == 0)
            v_bad = values[m_bad]
            v_ok  = values[m_ok]

            # histograms
            ax.hist(v_ok,  bins=bins, density=True, alpha=0.5, label='ok',
                    edgecolor='black', linewidth=0.5, color='skyblue')
            ax.hist(v_bad, bins=bins, density=True, alpha=0.5, label='worse',
                    edgecolor='black', linewidth=0.5, color='salmon')

            # KDE curves
            if len(v_ok) > 1:
                sns.kdeplot(v_ok, ax=ax, color='blue', lw=2, fill=False,
                            zorder=10, label='ok-kde',
                            bw_adjust=kde_bw if kde_bw else 1.0,
                            cut=0 if discrete else 3)
            if len(v_bad) > 1:
                sns.kdeplot(v_bad, ax=ax, color='red', lw=2, fill=False,
                            zorder=10, label='worse-kde',
                            bw_adjust=kde_bw if kde_bw else 1.0,
                            cut=0 if discrete else 3)

            ax.set_title(f"{name} (ok vs worse)")
            ax.set_xlabel(name)
            ax.set_ylabel("Density")
            ax.legend()
            ax.grid(alpha=0.2)

        if combine:
            # one figure with 3 subplots
            fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=160)
            _one_plot(axes[0], np.asarray(feat), y_worse, "Feature cosine (avg)")
            _one_plot(axes[1], np.asarray(sp),   y_worse_part, "Min shortest-path")
            _one_plot(axes[2], np.asarray(emb),  y_worse, "Embedding cosine (avg)")

            fname = os.path.join(outdir, f"{tag}_combined.png")
            fig.tight_layout()
            fig.savefig(fname)
            plt.close(fig)
            self.logger.info(f"[ExpUnlearnEffect] Saved combined figure: {fname}")

        else:
            # three separate figures
            for vals, ymask, name in [
                (feat, y_worse, "Feature cosine (avg)"),
                (sp, y_worse_part, "Min shortest-path"),
                (emb, y_worse, "Embedding cosine (avg)")
            ]:
                fig = plt.figure(figsize=(7.0, 5.0), dpi=160)
                ax = plt.gca()
                _one_plot(ax, np.asarray(vals), ymask, name)
                fname = os.path.join(outdir, f"{tag}_{name.replace(' ', '_').lower()}.png")
                fig.tight_layout()
                fig.savefig(fname)
                plt.close(fig)
                self.logger.info(f"[ExpUnlearnEffect] Saved figure: {fname}")
