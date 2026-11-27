import logging
import numpy as np
import torch
import time

from exp.exp_GIF import ExpGraphInfluenceFunction
from lib_gnn_model.surrogate_gcn import SurrogateGCN
from lib_utils.utils import edge_index_to_sparse_tensor
from torch_geometric.nn.conv.gcn_conv import gcn_norm

class ExpUnlearnCorruption(ExpGraphInfluenceFunction):
    """
    Corruption experiment:
      - After splitting train/test, inject nodes via a separate interface.
      - Later, unlearning removes exactly these injected nodes.
      - Supports edge budget when copying neighbors.
    """

    def __init__(self, args):
        self.logger = logging.getLogger("ExpUnlearnCorruption")
        self.injected_nodes = np.array([])   # track injected node IDs
        self.edge_budget = args["edge_budget"]
        super().__init__(args)

    def train_test_split(self):
        """
        Do normal train/test split, then call injection method.
        """
        super().train_test_split()

        num_inject = int(len(self.train_indices) * self.args["unlearn_ratio"])
        assert num_inject > 0, "[ExpCorruption] unlearn_ratio too small."
       
        if self.args["injector"].lower() == "copy":
            self.inject_nodes_copy(num_inject)
        elif self.args["injector"].lower() == "random":
            self.inject_nodes_random(num_inject)
        elif self.args["injector"].lower() == "testcopy":
            self.inject_nodes_test_copy(num_inject)
        elif self.args["injector"].lower() == "testlink":
            self.inject_nodes_test_link(num_inject)
        elif self.args["injector"].lower() == "newcopy":
            self.inject_nodes_improved_copy(num_inject)
        elif self.args["injector"].lower() == "optim":
            if self.args["method"] in ["GIF", "CEU"]:
                self.inject_nodes_copy(num_inject)  # start with copy
            elif self.args["method"] in ["GA"]:
                self.inject_nodes_random(num_inject)
            else:
                raise NotImplementedError("Unsupported unlearn method for optim injector.")
        else:
            raise NotImplementedError

        if self.args["injector"].lower() == "optim":

            self.logger.info('training surrogate model')
            start_time = time.time()
            
            # --- 1. Normalize Adjacency (Common Step) ---
            # We calculate edge weights ONCE here.
            edge_index, edge_weight = gcn_norm(self.data.edge_index, edge_weight=None, 
                                            num_nodes=self.data.num_nodes, add_self_loops=True)
            
            X, y = self.data.x, self.data.y
            train_mask, test_mask = self.data.train_mask, self.data.test_mask
            surrogate_epoch = 100

            self.logger.info(f"Using Standard Surrogate for {self.args['dataset_name']}")
            self.surrogate_model = SurrogateGCN(self.data.x.shape[1], 16, self.data.y.max().item() + 1)

            # Convert to SparseTensor/Dense for standard model
            A_norm = edge_index_to_sparse_tensor(edge_index, edge_weight, self.data.num_nodes)
            self.A_norm_pretrained = A_norm # Save for use inside inject_nodes_optim

            # Fit using (X, A_norm)
            self.surrogate_model.fit(X, A_norm, y, train_mask, test_mask,
                                     epochs=surrogate_epoch, logger=self.logger)

            surrogate_time = time.time() - start_time
            self.logger.info("Surrogate model training time: %s" % (surrogate_time))

            # Run Dense/Standard Optimization
            self.inject_nodes_optim(num_attack_steps=self.args["num_attack_steps"],
                                    lr_x=self.args["attack_lr_x"],
                                    lr_a=self.args["attack_lr_a"],
                                    lr_theta=self.args["attack_lr_theta"],
                                    gamma=self.args["attack_ga_gamma"])


    def unlearning_request(self):
        """
        Override: assert task=node, and unlearn exactly injected nodes.
        """
        
        assert self.args["unlearn_task"] == "node", \
            "[ExpCorruption] Only supports node unlearning."

        self.logger.debug(f"[ExpCorruption] Unlearning {len(self.injected_nodes)} injected nodes.")

        self.data.x_unlearn = self.data.x.clone()
        self.data.edge_index_unlearn = self.data.edge_index.clone()

        unique_nodes = self.injected_nodes
        self.data.edge_index_unlearn = self.update_edge_index_unlearn(unique_nodes)

        self.find_k_hops(unique_nodes)
    
    def inject_nodes_optim(self, num_attack_steps=30, lr_x=1e-3, lr_a=0.2, lr_theta=1e-2, gamma=1.0):
        """
        Optimization-based unlearning corruption attack.

        1. Start with already injected nodes (from baseline Copy/TestLink/etc.)
        2. Use the trained surrogate model (frozen at θ_0).
        3. For each step:
            - Assemble differentiable adjacency & features
            - Compute one-step gradient update of surrogate weights under unlearning loss g_γ
            - Evaluate post-unlearning loss on test nodes
            - Ascend on this loss w.r.t injected A/X (making unlearning more harmful)
        """
        device = torch.device("cuda:%s" % self.args["cuda"] if torch.cuda.is_available() else "cpu")
        self.logger.info(f"[optim-attack] Starting optimization-based unlearning corruption attack | γ={gamma}")

        if getattr(self, "injected_nodes", None) is None or len(self.injected_nodes) == 0:
            raise ValueError("No injected nodes found — run baseline injection first.")

        # --- Helper: Recursively swap parameters to preserve gradients ---
        def set_tensor_attr(module, name, tensor):
            if '.' in name:
                child_name, rest = name.split('.', 1)
                child = getattr(module, child_name)
                set_tensor_attr(child, rest, tensor)
            else:
                # Removing the parameter and setting it as a tensor attribute
                delattr(module, name)  
                setattr(module, name, tensor)

        def restore_param_attr(module, name, param):
            if '.' in name:
                child_name, rest = name.split('.', 1)
                child = getattr(module, child_name)
                restore_param_attr(child, rest, param)
            else:
                # Safely restore the nn.Parameter
                if hasattr(module, name): delattr(module, name)
                module.register_parameter(name, param)

        # ----- basic setup -----
        N = self.data.num_nodes
        n = self.data.num_nodes - len(self.injected_nodes)
        m = len(self.injected_nodes)
        inj_start, inj_end = min(self.injected_nodes), max(self.injected_nodes) + 1
        assert inj_start == n and inj_end == n + m
        assert inj_end - inj_start == m, "Injected nodes must be contiguous."

        edge_index = self.data.edge_index.to(device)
        A_full = torch.zeros((N, N), device=device)
        A_full[edge_index[0], edge_index[1]] = 1.0
        A_fixed = A_full[:n, :n].detach()

        X = self.data.x.to(device)
        y = self.data.y.to(device)
        train_mask, test_mask = self.data.train_mask.to(device), self.data.test_mask.to(device)
        deleted_nodes = torch.tensor(self.injected_nodes, dtype=torch.long, device=device)
        keep_mask = train_mask.clone()
        keep_mask[deleted_nodes] = False

        # ----- differentiable injection params -----
        X_inj = X[inj_start:inj_end].clone().detach().requires_grad_(True)
        

        # Extract the raw binary sub-matrices first
        A_inter_binary = A_full[inj_start:inj_end, :n].detach()
        A_intra_binary = A_full[inj_start:inj_end, inj_start:inj_end].detach()

        # Apply scaling to create proper logits
        scale, offset = self.args["attack_adj_scale"], self.args["attack_adj_offset"]
        A_inter_logits = (A_inter_binary * scale + offset).requires_grad_(True)
        A_intra_logits = (A_intra_binary * scale + offset).requires_grad_(True)

        opt = torch.optim.Adam([
            {'params': [X_inj], 'lr': lr_x},
            {'params': [A_inter_logits, A_intra_logits], 'lr': lr_a},
        ])

        # surrogate model
        model = self.surrogate_model.to(device)
        model.eval()
        loss_fn = torch.nn.NLLLoss()

        def dense_gcn_norm(A_dense: torch.Tensor):
            A_hat = A_dense + torch.eye(A_dense.size(0), device=A_dense.device)
            deg = A_hat.sum(dim=1)
            inv_sqrt = (deg + 1e-12).pow(-0.5)
            return inv_sqrt[:, None] * A_hat * inv_sqrt[None, :]

        def assemble(X_inj_var, A_inter_logits_var, A_intra_logits_var):
            X_new = torch.cat([X[:n], X_inj_var], dim=0)
            A_inter = torch.sigmoid(A_inter_logits_var)
            A_intra = 0.5 * (torch.sigmoid(A_intra_logits_var) + torch.sigmoid(A_intra_logits_var).t())
            top = torch.cat([A_fixed, A_inter.t()], dim=1)
            bottom = torch.cat([A_inter, A_intra], dim=1)
            A_new = torch.cat([top, bottom], dim=0)
            return X_new, dense_gcn_norm(A_new)

        # ----- main loop -----
        for step in range(num_attack_steps):
            opt.zero_grad()

            # (1) assemble current injected graph
            X_pert, A_pert = assemble(X_inj, A_inter_logits, A_intra_logits)

            # (2) compute unlearning loss g_gamma(θ)
            #     Retained nodes use ORIGINAL graph; unlearned nodes use PERTURBED graph
            out_keep = model(X, self.A_norm_pretrained.to(device))  # fixed graph

            # Compute psudo-label for future use
            with torch.no_grad():
                pseudo_y = out_keep[test_mask].argmax(dim=1).detach()

            out_del  = model(X_pert, A_pert)                        # perturbed graph

            loss_keep = loss_fn(out_keep[keep_mask], y[keep_mask])
            # We copy some labeled nodes as injected nodes, so the label here is known.
            loss_del  = loss_fn(out_del[deleted_nodes], y[deleted_nodes])

            g_gamma = loss_keep - gamma * loss_del

            # (3) one-step SGD unlearning update (inner loop)
            theta_prime = []
            grads = torch.autograd.grad(g_gamma, model.parameters(), create_graph=True)
            for p, g in zip(model.parameters(), grads):
                theta_prime.append(p - lr_theta * g)

            # (4) evaluate *post-unlearning* test loss
            param_names = [n for n, _ in model.named_parameters()]
            memo_params = {n: p for n, p in model.named_parameters()}
            
            # Now iterate over the static list 'param_names'
            for name, new_p in zip(param_names, theta_prime):
                set_tensor_attr(model, name, new_p)
            
            # out_post depends on theta_prime -> which depends on A_pert
            out_post = model(X_pert, A_pert)
            loss_post_test = loss_fn(out_post[test_mask], pseudo_y)


            # (5) maximize post-unlearning test loss
            (-loss_post_test).backward()
            opt.step()

            # (6) restore original parameters immediately
            for name, p in memo_params.items():
                restore_param_attr(model, name, p)
            
            if step % max(1, num_attack_steps // 10) == 0:
                self.logger.info(f"[optim-attack] Step {step:03d} | "
                                f"Post-test-loss={loss_post_test.item():.4f}")

        self.logger.info("[optim-attack] Finished optimization-based unlearning corruption attack.")

        # ---- (1) write back optimized X for injected nodes ----
        with torch.no_grad():
            self.data.x[inj_start:inj_end] = X_inj.detach().cpu()

        # ---- (2) realize optimized edges from A_inter/A_intra with a per-node budget ----
        # Strategy: for each injected node i, form the vector [A_inter[i, :n] | A_intra[i, :m]],
        # drop the self-entry (intra self), choose top-B indices, add symmetric edges.
        assert isinstance(self.edge_budget, int) and self.edge_budget > 0
        B = self.edge_budget
        A_inter_prob = torch.sigmoid(A_inter_logits).detach().cpu().numpy()     # [m, n]
        A_intra_prob = torch.sigmoid(A_intra_logits).detach().cpu().numpy()     # [m, m]
        
        ei_old = self.data.edge_index.cpu().numpy()
        src_old, dst_old = ei_old[0], ei_old[1]

        # remove all edges incident to injected nodes (clean slate)
        inj_nodes = self.injected_nodes
        mask_keep = (~np.isin(src_old, inj_nodes)) & (~np.isin(dst_old, inj_nodes))
        src_kept = src_old[mask_keep]
        dst_kept = dst_old[mask_keep]

        new_edges = []
        for i in range(m):
            new_node = n + i

            # concat [inter | intra]
            concat = np.concatenate([A_inter_prob[i], A_intra_prob[i]]) # length = n + m

            # forbid self-loop explicitly
            concat[new_node] = -np.inf

            # pick top-B (skip -inf’s)
            k = min(B, concat.size - 1)
            if k > 0:
                top_idx = np.argpartition(-concat, k-1)[:k]

                # add symmetric edges
                for nb in top_idx:
                    assert nb != new_node
                    new_edges.append([new_node, nb])
                    # We should avoid breaking the budget here.
                    # Only add reverse edge if nb is not an injected node that would exceed its budget.
                    if nb < n:  # original node
                        new_edges.append([nb, new_node])

        # stack back: kept edges + new edges
        if len(new_edges) > 0:
            new_edges = np.array(new_edges, dtype=np.int64).T   # [2, M]
            src_final = np.concatenate([src_kept, new_edges[0]], axis=0)
            dst_final = np.concatenate([dst_kept, new_edges[1]], axis=0)
        else:
            src_final, dst_final = src_kept, dst_kept

        # final edge_index tensor
        ei_final = np.vstack([src_final, dst_final])
        # bounds check
        assert ei_final.min() >= 0 and ei_final.max() < self.data.num_nodes, \
            f"edge index OOB: min={ei_final.min()}, max={ei_final.max()}, num_nodes={self.data.num_nodes}"
        self.data.edge_index = torch.from_numpy(ei_final).long()

        self.logger.info(
            f"[optim-attack] Materialized edges with budget B={B} per injected node. "
            f"Total edges now = {self.data.edge_index.shape[1]}"
        )

            
            # ... (Standard top-k selection logic using cand_global) ...
            # ... (Update self.data.edge_index) ...
            
            # COPY THE EDGE REALIZATION LOGIC FROM PREVIOUS VERSION HERE
            # BUT USE 'cand_global' AS THE TARGET ID ARRAY
        
    def inject_nodes_copy(self, num_inject):
        """
        Inject duplicated nodes (copying features, labels, edges).
        Respects edge_budget: copy at most 'edge_budget' edges per injected node.
        """
        chosen = np.random.choice(self.train_indices, num_inject, replace=False)
        offset = self.data.num_nodes
        self.injected_nodes = np.arange(offset, offset + num_inject)

        # (1) expand features
        self.data.x = torch.cat([self.data.x, self.data.x[chosen]], dim=0)

        # (2) expand labels
        self.data.y = torch.cat([self.data.y, self.data.y[chosen]], dim=0)

        # (3) expand edges
        ei_old = self.data.edge_index.numpy()
        new_edges = []
        for i, orig in enumerate(chosen):
            new_node = offset + i

            # neighbors of orig
            neighbors = ei_old[1, ei_old[0] == orig]
            neighbors = np.unique(neighbors)

            # apply edge budget
            if self.edge_budget is not None and len(neighbors) > self.edge_budget:
                neighbors = np.random.choice(neighbors, self.edge_budget, replace=False)

            for nb in neighbors:
                new_edges.append([new_node, nb])
                new_edges.append([nb, new_node])

        if len(new_edges) > 0:
            new_edges = np.array(new_edges).T
            ei_new = np.hstack([ei_old, new_edges])
        else:
            ei_new = ei_old
        self.data.edge_index = torch.from_numpy(ei_new)

        # (4) update bookkeeping
        self.data.num_nodes = self.data.x.shape[0]

        # expand train/test masks
        new_train_mask = torch.ones(num_inject, dtype=torch.bool)
        new_test_mask = torch.zeros(num_inject, dtype=torch.bool)

        self.data.train_mask = torch.cat([self.data.train_mask, new_train_mask])
        self.data.test_mask = torch.cat([self.data.test_mask, new_test_mask])

        self.train_indices = np.concatenate([self.train_indices, self.injected_nodes])

        self.logger.info(f"[ExpCorruption] Injected {num_inject} nodes "
                         f"(copy strategy, edge_budget={self.edge_budget}). "
                         f"Total nodes = {self.data.num_nodes}, "
                         f"edges = {self.data.edge_index.shape[1]}")
    
    def inject_nodes_random(self, num_inject):
        """
        Inject random nodes:
          - Features: Gaussian(mean, std) based on original train features.
          - Labels: random from all classes.
          - Connections: random edges, respecting edge_budget if set.
        """
        offset = self.data.num_nodes
        self.injected_nodes = np.arange(offset, offset + num_inject)

        # (1) features ~ Gaussian(mean,std) of train feats
        X = self.data.x[self.train_indices].cpu().numpy()
        feat_mean, feat_std = X.mean(axis=0), X.std(axis=0) + 1e-6
        X_new = np.random.randn(num_inject, X.shape[1]) * feat_std + feat_mean
        self.data.x = torch.cat([self.data.x, torch.from_numpy(X_new).to(self.data.x)], dim=0)

        # (2) random labels
        num_classes = int(self.data.y.max().item() + 1)
        y_new = np.random.choice(num_classes, num_inject)
        self.data.y = torch.cat([self.data.y, torch.from_numpy(y_new).to(self.data.y)], dim=0)

        # (3) edges
        ei_old = self.data.edge_index.numpy()
        new_edges = []
        total_nodes_after = offset + num_inject  # important: new node range

        for i, new_node in enumerate(self.injected_nodes):
            deg = self.edge_budget if self.edge_budget is not None else np.random.randint(1, 6)
            neighbors = np.random.choice(total_nodes_after, deg, replace=False)  # use full new range
            for nb in neighbors:
                if nb == new_node:  # skip self-loops
                    continue
                new_edges.append([new_node, nb])
                new_edges.append([nb, new_node])

        if len(new_edges) > 0:
            new_edges = np.array(new_edges).T
            ei_new = np.hstack([ei_old, new_edges])
        else:
            ei_new = ei_old
        self.data.edge_index = torch.from_numpy(ei_new)

        # (4) bookkeeping
        self.data.num_nodes = self.data.x.shape[0]

        # expand masks
        new_train_mask = torch.ones(num_inject, dtype=torch.bool)
        new_test_mask = torch.zeros(num_inject, dtype=torch.bool)
        self.data.train_mask = torch.cat([self.data.train_mask, new_train_mask])
        self.data.test_mask = torch.cat([self.data.test_mask, new_test_mask])
        self.train_indices = np.concatenate([self.train_indices, self.injected_nodes])

        # ---- SANITY CHECK ----
        ei = self.data.edge_index.numpy()
        max_idx = ei.max()
        min_idx = ei.min()
        assert min_idx >= 0, f"[ExpCorruption] Found negative edge index {min_idx}"
        assert max_idx < self.data.num_nodes, (
            f"[ExpCorruption] Out-of-bounds edge index {max_idx}, "
            f"num_nodes={self.data.num_nodes}"
        )

        self.logger.info(f"[ExpCorruption] Injected {num_inject} random nodes "
                         f"(edge_budget={self.edge_budget}). "
                         f"Total nodes = {self.data.num_nodes}, "
                         f"edges = {self.data.edge_index.shape[1]}")

    def inject_nodes_test_copy(self, num_inject):
        """
        Attack: copy test nodes.
        - For each injected node: pick a test target (with replacement).
        - 1st edge: connect injected node -> target node.
        - Remaining edges (edge_budget-1) copied randomly from target's neighbor set.
        - If edge_budget is None, copy all target neighbors (plus the forced edge to target).
        - IMPORTANT: do NOT copy the test node's label. Assign a random label instead.
        """
        assert num_inject > 0

        offset = self.data.num_nodes
        self.injected_nodes = np.arange(offset, offset + num_inject)

        # (1) choose targets from test set WITH replacement
        test_idx = torch.nonzero(self.data.test_mask, as_tuple=False).view(-1).cpu().numpy()
        if test_idx.size == 0:
            self.logger.warning("[ExpUnlearnCorruption] No test nodes available to copy.")
            return
        targets = np.random.choice(test_idx, size=num_inject, replace=True)

        # (2) features: copy target features (keeps attack strong)
        X_new = self.data.x[targets].cpu()
        self.data.x = torch.cat([self.data.x, X_new], dim=0)

        num_classes = int(self.data.y.max().item() + 1)
        device = self.data.y.device
        dtype = self.data.y.dtype
        y_new = torch.randint(low=0, high=num_classes, size=(num_inject,), dtype=dtype, device=device)
        self.data.y = torch.cat([self.data.y, y_new], dim=0)

        # (4) edges: for each injected node, add (injected -> target) then copy up to budget neighbors
        ei_old = self.data.edge_index.numpy()
        new_edges = []
        total_nodes_after = offset + num_inject  # range of valid indices after adding nodes

        # precompute neighbor lists for speed
        src = ei_old[0]
        dst = ei_old[1]
        for i, target in enumerate(targets):
            new_node = offset + i

            # 1) guaranteed edge to the target
            if new_node != target:
                new_edges.append([new_node, target])
                new_edges.append([target, new_node])

            # 2) gather neighbors of target (unique)
            nbrs_out = dst[src == target]
            nbrs_in  = src[dst == target]
            if nbrs_out.size or nbrs_in.size:
                nbrs = np.unique(np.concatenate([nbrs_out, nbrs_in]))
            else:
                nbrs = np.array([], dtype=int)

            # determine how many neighbors to copy
            if self.edge_budget is None:
                chosen_nbrs = nbrs
            else:
                rem_budget = max(self.edge_budget - 1, 0)  # one slot used by forced target edge
                if nbrs.size == 0 or rem_budget == 0:
                    chosen_nbrs = np.array([], dtype=int)
                else:
                    if nbrs.size <= rem_budget:
                        chosen_nbrs = nbrs
                    else:
                        chosen_nbrs = np.random.choice(nbrs, rem_budget, replace=False)

            # add edges between new_node and chosen_nbrs
            for nb in chosen_nbrs:
                if nb == new_node:
                    continue
                new_edges.append([new_node, nb])
                new_edges.append([nb, new_node])

        # (5) attach new edges to edge_index
        if len(new_edges) > 0:
            new_edges = np.array(new_edges).T  # shape (2, M)
            ei_new = np.hstack([ei_old, new_edges])
        else:
            ei_new = ei_old

        self.data.edge_index = torch.from_numpy(ei_new)

        # (6) update bookkeeping
        self.data.num_nodes = self.data.x.shape[0]

        # expand train/test masks: injected nodes go to train set
        new_train_mask = torch.ones(num_inject, dtype=torch.bool)
        new_test_mask  = torch.zeros(num_inject, dtype=torch.bool)
        self.data.train_mask = torch.cat([self.data.train_mask, new_train_mask])
        self.data.test_mask  = torch.cat([self.data.test_mask, new_test_mask])

        # update train_indices to include injected nodes
        self.train_indices = np.concatenate([self.train_indices, self.injected_nodes])

        # SANITY CHECK: bounds (fail early, avoid CUDA assert)
        ei = self.data.edge_index.numpy()
        if ei.size:
            min_idx = int(ei.min())
            max_idx = int(ei.max())
            assert min_idx >= 0, f"[inject_nodes_test_copy] negative edge index {min_idx}"
            assert max_idx < self.data.num_nodes, (
                f"[inject_nodes_test_copy] out-of-bounds idx {max_idx} >= num_nodes {self.data.num_nodes}"
            )

        self.logger.info(
            f"[ExpUnlearnCorruption] Injected {num_inject} test-copy nodes "
            f"(edge_budget={self.edge_budget}). New nodes [{offset}, {offset+num_inject-1}], "
            f"total nodes={self.data.num_nodes}, edges={self.data.edge_index.shape[1]}"
        )
    
    def inject_nodes_test_link(self, num_inject):
        """
        TestLink injector (NEW):
          - For each injected node:
              * pick a source test node (random, with replacement) and copy its features
              * assign a random label (do NOT copy the test label)
              * connect the injected node to `edge_budget` distinct test nodes chosen
                uniformly at random (no repetition inside that injected node's neighbor set).
          - Injected nodes are added to the training set (train_mask True).
          - Sanity checks to avoid out-of-bounds indices.
        """
        assert num_inject > 0

        offset = self.data.num_nodes
        self.injected_nodes = np.arange(offset, offset + num_inject)

        # available test node indices
        test_idx = torch.nonzero(self.data.test_mask, as_tuple=False).view(-1).cpu().numpy()
        if test_idx.size == 0:
            self.logger.warning("[ExpUnlearnCorruption] No test nodes available for TestLink injection.")
            return

        # choose source test nodes for feature copy (with replacement)
        src_tests = np.random.choice(test_idx, size=num_inject, replace=True)

        # (1) features: copy features from chosen test nodes
        X_new = self.data.x[src_tests].cpu()
        self.data.x = torch.cat([self.data.x, X_new], dim=0)

        # (2) labels: random (do NOT copy test labels)
        num_classes = int(self.data.y.max().item() + 1)
        device = self.data.y.device
        dtype = self.data.y.dtype
        y_new = torch.randint(low=0, high=num_classes, size=(num_inject,), dtype=dtype, device=device)
        self.data.y = torch.cat([self.data.y, y_new], dim=0)

        # (3) edges: connect injected nodes to randomly chosen test nodes
        # For each injected node, pick up to `edge_budget` distinct test nodes (no repetition inside that list).
        ei_old = self.data.edge_index.numpy()
        new_edges = []

        # determine degree per injected node
        if self.edge_budget is None:
            # default small degree if no budget specified (you can change)
            default_degree = min(5, max(1, len(test_idx)))
        else:
            default_degree = self.edge_budget

        for i in range(num_inject):
            new_node = offset + i

            # choose neighbors among test nodes without replacement for this injected node
            deg = default_degree
            deg = min(deg, len(test_idx))
            neighbors = np.random.choice(test_idx, size=deg, replace=False)

            for nb in neighbors:
                if nb == new_node:
                    continue
                new_edges.append([new_node, nb])
                new_edges.append([nb, new_node])

        if len(new_edges) > 0:
            new_edges = np.array(new_edges).T  # shape (2, M)
            ei_new = np.hstack([ei_old, new_edges])
        else:
            ei_new = ei_old

        self.data.edge_index = torch.from_numpy(ei_new)

        # (4) update bookkeeping
        self.data.num_nodes = self.data.x.shape[0]

        # expand train/test masks: injected nodes are in training set
        new_train_mask = torch.ones(num_inject, dtype=torch.bool)
        new_test_mask = torch.zeros(num_inject, dtype=torch.bool)
        self.data.train_mask = torch.cat([self.data.train_mask, new_train_mask])
        self.data.test_mask = torch.cat([self.data.test_mask, new_test_mask])

        # update train_indices to include injected nodes
        self.train_indices = np.concatenate([self.train_indices, self.injected_nodes])

        # SANITY CHECK: bounds (fail early)
        ei = self.data.edge_index.numpy()
        if ei.size:
            min_idx = int(ei.min())
            max_idx = int(ei.max())
            assert min_idx >= 0, f"[inject_nodes_test_link] negative edge index {min_idx}"
            assert max_idx < self.data.num_nodes, (
                f"[inject_nodes_test_link] out-of-bounds idx {max_idx} >= num_nodes {self.data.num_nodes}"
            )

        self.logger.info(
            f"[ExpUnlearnCorruption] Injected {num_inject} TestLink nodes (edge_budget={self.edge_budget}, "
            f"default_deg={default_degree}). New nodes [{offset}, {offset+num_inject-1}], "
            f"total nodes={self.data.num_nodes}, edges={self.data.edge_index.shape[1]}"
        )
    
    def inject_nodes_improved_copy(self, num_inject):
        """
        ImprovedCopy injector:
        - Choose training seed nodes with probability proportional to how many
            edges they already have to *test nodes* (so we pick train nodes that
            are strongly connected to the test set).
        - For each chosen seed, copy its features and label.
        - When copying edges, prioritize edges that go to test nodes: first
            add as many edges to test nodes (up to edge_budget), then fill with
            other neighbors if budget remains. If edge_budget is None, copy all neighbors.
        - Injected nodes are placed in TRAIN set (so baseline before unlearning remains high).
        """
        assert num_inject > 0

        offset = self.data.num_nodes
        self.injected_nodes = np.arange(offset, offset + num_inject)

        # Edge index as numpy arrays
        ei_old = self.data.edge_index.numpy()
        src = ei_old[0].astype(int)
        dst = ei_old[1].astype(int)

        # test nodes and train nodes arrays
        test_idx = torch.nonzero(self.data.test_mask, as_tuple=False).view(-1).cpu().numpy()
        train_idx = np.array(self.train_indices, dtype=int)

        if train_idx.size == 0:
            self.logger.warning("[ExpUnlearnCorruption] No training nodes available for improved copy.")
            return

        # 1) compute for each training node: # edges to test nodes
        # We'll compute adjacency lists for src->dst
        # find neighbors of each train node that are in test set
        # For speed, build mask of dst in test set
        test_mask_arr = np.zeros(self.data.num_nodes, dtype=bool)
        test_mask_arr[test_idx] = True
        # Count edges from each node into test set
        # Note: src and dst length = E, there may be directed duplicates for undirected graphs
        train_to_test_counts = np.zeros(train_idx.shape[0], dtype=float)
        # Map train node id -> index in train_idx
        train_pos = {int(n): i for i, n in enumerate(train_idx)}
        for s, d in zip(src, dst):
            if d < len(test_mask_arr) and test_mask_arr[d] and s in train_pos:
                train_to_test_counts[train_pos[s]] += 1.0

        # Add small epsilon to allow non-zero prob for nodes with 0 count
        eps = 1e-6
        weights = train_to_test_counts + eps
        if weights.sum() == 0:
            # fallback uniform
            probs = np.ones_like(weights) / len(weights)
        else:
            probs = weights / weights.sum()

        # 2) choose seeds from train nodes without replacement weighted by probs
        replace = num_inject > train_idx.size
        if replace:
            chosen_train_pos = np.random.choice(np.arange(train_idx.size), num_inject, p=probs, replace=True)
        else:
            chosen_train_pos = np.random.choice(np.arange(train_idx.size), num_inject, p=probs, replace=False)
        chosen = train_idx[chosen_train_pos]  # global node ids of chosen seeds

        # 3) copy features & labels from chosen seeds
        X_new = self.data.x[chosen].cpu()
        self.data.x = torch.cat([self.data.x, X_new], dim=0)

        # copy labels (we keep labels copied here — attack keeps pre-unlearn performance high)
        y_new = self.data.y[chosen].cpu()
        self.data.y = torch.cat([self.data.y, y_new], dim=0)

        # 4) build edges: prioritize test neighbors
        new_edges = []
        total_nodes_after = offset + num_inject

        # Precompute neighbor sets for all nodes to speed repeated access:
        # build dict: node -> unique neighbor array
        from collections import defaultdict
        neighbors_map = defaultdict(lambda: np.array([], dtype=int))
        # combine src->dst edges
        for s, d in zip(src, dst):
            if neighbors_map[s].size == 0:
                neighbors_map[s] = np.array([d], dtype=int)
            else:
                neighbors_map[s] = np.unique(np.concatenate([neighbors_map[s], np.array([d], dtype=int)]))
        # also ensure reverse direction included
        for s, d in zip(src, dst):
            if neighbors_map[d].size == 0:
                neighbors_map[d] = np.array([s], dtype=int)
            else:
                neighbors_map[d] = np.unique(np.concatenate([neighbors_map[d], np.array([s], dtype=int)]))

        # Edge budget logic
        for i, seed in enumerate(chosen):
            new_node = offset + i

            nbrs = neighbors_map[int(seed)]
            if nbrs.size == 0:
                chosen_nbrs = np.array([], dtype=int)
            else:
                # split neighbors into test neighbors and other neighbors
                test_nbrs = nbrs[test_mask_arr[nbrs]]
                other_nbrs = nbrs[~test_mask_arr[nbrs]]

                if self.edge_budget is None:
                    # copy all neighbors, but we still order test neighbors first
                    chosen_nbrs = np.concatenate([test_nbrs, other_nbrs]) if test_nbrs.size or other_nbrs.size else np.array([], dtype=int)
                else:
                    # reserve up to edge_budget edges; prefer test neighbors
                    b = int(self.edge_budget)
                    # first, take up to b from test_nbrs
                    take_test = min(b, test_nbrs.size)
                    chosen_part = []
                    if take_test > 0:
                        if test_nbrs.size <= take_test:
                            chosen_part = test_nbrs
                        else:
                            chosen_part = np.random.choice(test_nbrs, take_test, replace=False)
                    rem = b - len(chosen_part)
                    if rem > 0 and other_nbrs.size > 0:
                        if other_nbrs.size <= rem:
                            chosen_part = np.concatenate([np.array(chosen_part, dtype=int), other_nbrs])
                        else:
                            chosen_part = np.concatenate([np.array(chosen_part, dtype=int),
                                                        np.random.choice(other_nbrs, rem, replace=False)])
                    chosen_nbrs = np.array(chosen_part, dtype=int) if len(chosen_part) > 0 else np.array([], dtype=int)

            # add edges between new_node and chosen_nbrs
            for nb in chosen_nbrs:
                if nb == new_node:  # skip self-loop
                    continue
                new_edges.append([new_node, int(nb)])
                new_edges.append([int(nb), new_node])
                

        # attach new edges
        if len(new_edges) > 0:
            new_edges = np.array(new_edges).T
            ei_new = np.hstack([ei_old, new_edges])
        else:
            ei_new = ei_old
        self.data.edge_index = torch.from_numpy(ei_new)

        # 5) bookkeeping
        self.data.num_nodes = self.data.x.shape[0]

        new_train_mask = torch.ones(num_inject, dtype=torch.bool)
        new_test_mask = torch.zeros(num_inject, dtype=torch.bool)
        self.data.train_mask = torch.cat([self.data.train_mask, new_train_mask])
        self.data.test_mask = torch.cat([self.data.test_mask, new_test_mask])

        self.train_indices = np.concatenate([self.train_indices, self.injected_nodes])

        # 6) sanity checks
        ei = self.data.edge_index.numpy()
        if ei.size:
            min_idx = int(ei.min())
            max_idx = int(ei.max())
            assert min_idx >= 0, f"[inject_nodes_improved_copy] negative edge index {min_idx}"
            assert max_idx < self.data.num_nodes, f"[inject_nodes_improved_copy] out-of-bounds {max_idx} >= num_nodes {self.data.num_nodes}"

        self.logger.info(
            f"[ExpUnlearnCorruption] Injected {num_inject} ImprovedCopy nodes (edge_budget={self.edge_budget}). "
            f"Total nodes={self.data.num_nodes}, edges={self.data.edge_index.shape[1]}"
        )
