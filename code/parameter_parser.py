import argparse


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def parameter_parser():
    """
    A method to parse up command line parameters.
    The default hyper-parameters give a good quality representation without grid search.
    """
    parser = argparse.ArgumentParser()

    ######################### general parameters ################################
    parser.add_argument('--is_vary', type=bool, default=False, help='control whether to use multiprocess')
    parser.add_argument('--cuda', type=int, default=3, help='specify gpu')
    parser.add_argument('--num_threads', type=int, default=1)
    parser.add_argument('--exp', type=str, default='Corruption', 
                        choices=["Unlearn", "Corruption"])
    parser.add_argument('--method', type=str, default='GIF', choices=["GIF", "Retrain", "IF",
                                                                      "CEU", "GA"])

    ########################## unlearning task parameters ######################
    parser.add_argument('--dataset_name', type=str, default='citeseer',
                        choices=["cora", "citeseer", "pubmed",
                                 "CS", "Physics", "lastfm-asia"])
    parser.add_argument('--unlearn_task', type=str, default='edge', choices=["edge", "node", 'feature'])
    parser.add_argument('--unlearn_ratio', type=float, default=0.1)

    ########################## training parameters ###########################
    parser.add_argument('--is_split', type=str2bool, default=True, help='splitting train/test data')
    parser.add_argument('--test_ratio', type=float, default=0.1)
    parser.add_argument('--use_test_neighbors', type=str2bool, default=True)
    parser.add_argument('--is_use_node_feature', type=str2bool, default=False)
    parser.add_argument('--target_model', type=str, default='GAT', choices=["SAGE", "GAT", 'MLP', "GCN", "GIN","SGC"])
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--num_runs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=99999)
    parser.add_argument('--test_batch_size', type=int, default=99999)
    
    ########################## corruption parameters ###########################

    parser.add_argument('--edge_budget', type=int, default=5,
                        help='Numer of injected edges per inserted node')
    parser.add_argument('--injector', type=str, default='Optim',
                        choices=['Random', 'Copy', 'TestCopy', 'TestLink', 
                                 'NewCopy', 'Optim'],
                        help='Type of node injector to use')
    parser.add_argument('--external_path', type=str, default='',
                        help='Path to external injected graph data (if injector is External)')
    parser.add_argument('--num_attack_steps', type=int, default=10,
                        help='Number of steps to train X_inj and A_inj')
    parser.add_argument('--attack_lr_x', type=float, default=5e-4,
                        help='Learning rate to train X_inj')
    parser.add_argument('--attack_lr_a', type=float, default=0.5,
                        help='Learning rate to train A_inj')
    parser.add_argument('--attack_lr_theta', type=float, default=0.1,
                        help='Learning rate for gradient ascent on surrogate model parameters')
    parser.add_argument('--attack_ga_gamma', type=float, default=1.0,
                        help='unlearn/retain balance for gradient ascent on surrogate model parameters')
    parser.add_argument('--attack_adj_scale', type=float, default=1.0, 
                        help='Scale for logit initialization (0/1 -> logits)')
    parser.add_argument('--attack_adj_offset', type=float, default=0.0, 
                        help='Offset for logit initialization (0/1 -> logits)')

    ########################## GIF parameters ###########################
    parser.add_argument('--iteration', type=int, default=5)
    parser.add_argument('--scale', type=int, default=500)
    parser.add_argument('--damp', type=float, default=0.0)

    ########################## CEU/GA parameters ###########################
    parser.add_argument('--ceu_noise_var', type=float, default=0.001)
    parser.add_argument('--ga_neg_alpha', type=float, default=0.5)
    parser.add_argument('--ga_epochs', type=int, default=5)

    args = vars(parser.parse_args())

    return args
