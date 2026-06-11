import argparse
import os
import pickle
import random
from pathlib import Path


KNOWN_N_NODES = {
    'Tmall': 40727,
    'retailrocket': 36968,
    'amazon': 18888,
}
REQUIRED_DATA_FILES = ('train.txt', 'test.txt', 'all_train_seq.txt')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='Tmall', help='dataset name')
    parser.add_argument('--data_dir', default=None, help='directory containing MDHG pickle files')
    parser.add_argument('--n_node', type=int, default=None, help='number of items')
    parser.add_argument('--epoch', type=int, default=20, help='number of epochs to train for')
    parser.add_argument('--batchSize', type=int, default=100, help='input batch size')
    parser.add_argument('--embSize', type=int, default=100, help='embedding size')
    parser.add_argument('--l2', type=float, default=1e-5, help='l2 penalty')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--layer', type=int, default=2, help='the number of layer used')
    parser.add_argument('--beta', type=float, default=0.005, help='ssl task maginitude')
    parser.add_argument('--lam', type=float, default=0.0001, help='diff task maginitude')
    parser.add_argument('--eps', type=float, default=0.2, help='eps')
    parser.add_argument('--K1', type=int, default=80, help='numbers')
    parser.add_argument('--K2', type=int, default=50, help='numbers')
    parser.add_argument('--K3', type=int, default=20, help='numbers')
    parser.add_argument('--dropout', type=float, default=0.5, help='dropout rate')
    parser.add_argument('--gpu_id', default=None, help='physical GPU id exposed to MDHG')
    parser.add_argument('--seed', type=int, default=None, help='optional deterministic seed')
    parser.add_argument('--topk', type=int, default=50, help='prediction export ranking length')
    parser.add_argument(
        '--prediction_output_path',
        default=None,
        help='optional final-epoch top-k JSON output path',
    )
    parser.add_argument(
        '--epoch_metrics_output_path',
        default=None,
        help='optional per-epoch diagnostic metrics JSONL output path',
    )
    parser.add_argument(
        '--per_epoch_prediction_dir',
        default=None,
        help='optional directory for diagnostic per-epoch top-k JSON files',
    )
    parser.add_argument('--alpha', type=float, default=0.2, help='Alpha for the leaky_relu.')
    return parser.parse_args()


opt = parse_args()
if opt.gpu_id is not None:
    os.environ['CUDA_VISIBLE_DEVICES'] = str(opt.gpu_id)

# CUDA visibility must be configured before importing model.py or constructing tensors.
import numpy as np
import torch
from torch import nn

from util import Data
from model import MDHG, prepare_diagnostic_outputs, train_test, trans_to_cuda


def reset_parameters(model):
    for layer in model.modules():
        if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.Embedding):
            nn.init.xavier_uniform_(layer.weight)


def init_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_data_dir_and_n_node(options):
    if options.data_dir is not None:
        if options.n_node is None:
            raise ValueError('--n_node is required when --data_dir is provided.')
        data_dir = Path(options.data_dir)
        n_node = options.n_node
    else:
        data_dir = Path('datasets') / options.dataset
        if options.n_node is not None:
            n_node = options.n_node
        elif options.dataset in KNOWN_N_NODES:
            n_node = KNOWN_N_NODES[options.dataset]
        else:
            raise ValueError(
                "Cannot safely determine n_node for dataset '%s'. Provide --n_node explicitly."
                % options.dataset
            )
    if n_node <= 0:
        raise ValueError('--n_node must be a positive integer.')
    return data_dir, n_node


def load_and_validate_data(data_dir, n_node):
    missing = [name for name in REQUIRED_DATA_FILES if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            'MDHG data directory is missing required files: %s'
            % ', '.join(str(data_dir / name) for name in missing)
        )

    with (data_dir / 'train.txt').open('rb') as handle:
        train_data = pickle.load(handle)
    with (data_dir / 'test.txt').open('rb') as handle:
        test_data = pickle.load(handle)
    with (data_dir / 'all_train_seq.txt').open('rb') as handle:
        all_train = pickle.load(handle)

    _validate_pairs('train.txt', train_data, n_node)
    _validate_pairs('test.txt', test_data, n_node)
    _validate_sessions('all_train_seq.txt', all_train, n_node)
    return train_data, test_data, all_train


def _validate_pairs(name, data, n_node):
    if not isinstance(data, tuple) or len(data) != 2:
        raise ValueError('%s must be a pickle tuple: (list[list[int]], list[int]).' % name)
    sessions, labels = data
    if not isinstance(sessions, list) or not isinstance(labels, list):
        raise ValueError('%s must contain list-valued sessions and labels.' % name)
    if len(sessions) != len(labels):
        raise ValueError('%s sessions and labels must have the same length.' % name)
    _validate_sessions(name + ' sessions', sessions, n_node)
    for index, label in enumerate(labels):
        _validate_item_id(label, n_node, '%s label[%d]' % (name, index))


def _validate_sessions(name, sessions, n_node):
    if not isinstance(sessions, list):
        raise ValueError('%s must be a list of item-id lists.' % name)
    for session_index, session in enumerate(sessions):
        if not isinstance(session, list) or not session:
            raise ValueError('%s session[%d] must be a non-empty list.' % (name, session_index))
        for item_index, item in enumerate(session):
            _validate_item_id(
                item,
                n_node,
                '%s session[%d][%d]' % (name, session_index, item_index),
            )


def _validate_item_id(item, n_node, location):
    if not isinstance(item, (int, np.integer)):
        raise ValueError('%s must be an integer item id.' % location)
    item = int(item)
    if item < 1 or item > n_node:
        raise ValueError(
            '%s=%d is outside the required external item-id range 1..%d. '
            'Item id 0 is reserved for padding.' % (location, item, n_node)
        )


def main():
    print(opt)
    if opt.epoch <= 0:
        raise ValueError('--epoch must be a positive integer.')
    if opt.batchSize <= 0:
        raise ValueError('--batchSize must be a positive integer.')
    if opt.topk <= 0:
        raise ValueError('--topk must be a positive integer.')
    if not torch.cuda.is_available():
        raise RuntimeError(
            'MDHG Phase 1A requires CUDA because the original model constructs '
            'torch.cuda.FloatTensor values directly.'
        )
    torch.cuda.set_device(0)
    if opt.seed is not None:
        init_seed(opt.seed)

    data_dir, n_node = resolve_data_dir_and_n_node(opt)
    prepare_diagnostic_outputs(
        opt.epoch_metrics_output_path,
        opt.per_epoch_prediction_dir,
    )
    train_data, test_data, all_train = load_and_validate_data(data_dir, n_node)
    train_data = Data(train_data, all_train, shuffle=False, n_node=n_node)
    test_data = Data(test_data, all_train, shuffle=False, n_node=n_node)
    model = trans_to_cuda(MDHG(R=train_data.R, adj1=train_data.adj1, adj2=train_data.adj2,
                               adjacency=train_data.adjacency, adjacency_T=train_data.adjacency_T,
                               adjacency1=train_data.adjacency1, R1=train_data.R1, n_node=n_node,
                               lr=opt.lr, l2=opt.l2, beta=opt.beta, lam=opt.lam, eps=opt.eps,
                               layers=opt.layer, emb_size=opt.embSize, batch_size=opt.batchSize,
                               dataset=opt.dataset, K1=opt.K1, K2=opt.K2, K3=opt.K3,
                               dropout=opt.dropout, alpha=opt.alpha))
    reset_parameters(model)
    top_K = [5, 10, 20, 50]
    best_results = {}
    for K in top_K:
        best_results['epoch%d' % K] = [0, 0, 0]
        best_results['metric%d' % K] = [0, 0, 0]

    for epoch in range(opt.epoch):
        print('-------------------------------------------------------')
        print('epoch: ', epoch)
        prediction_output_path = opt.prediction_output_path if epoch == opt.epoch - 1 else None
        metrics, total_loss = train_test(
            model,
            train_data,
            test_data,
            epoch,
            prediction_output_path=prediction_output_path,
            requested_topk=opt.topk,
            epoch_metrics_output_path=opt.epoch_metrics_output_path,
            per_epoch_prediction_dir=opt.per_epoch_prediction_dir,
        )
        for K in top_K:
            metrics['hit%d' % K] = np.mean(metrics['hit%d' % K]) * 100
            metrics['mrr%d' % K] = np.mean(metrics['mrr%d' % K]) * 100
            metrics['ndcg%d' % K] = np.mean(metrics['ndcg%d' % K]) * 100
            if best_results['metric%d' % K][0] < metrics['hit%d' % K]:
                best_results['metric%d' % K][0] = metrics['hit%d' % K]
                best_results['epoch%d' % K][0] = epoch
            if best_results['metric%d' % K][1] < metrics['mrr%d' % K]:
                best_results['metric%d' % K][1] = metrics['mrr%d' % K]
                best_results['epoch%d' % K][1] = epoch
            if best_results['metric%d' % K][2] < metrics['ndcg%d' % K]:
                best_results['metric%d' % K][2] = metrics['ndcg%d' % K]
                best_results['epoch%d' % K][2] = epoch
        print(metrics)
        for K in top_K:
            print('train_loss:\t%.4f\tRecall@%d: %.4f\tMRR%d: %.4f\tNDCG%d: %.4f\tEpoch: %d,  %d, %d' %
                  (total_loss, K, best_results['metric%d' % K][0], K, best_results['metric%d' % K][1],
                   K, best_results['metric%d' % K][2], best_results['epoch%d' % K][0], best_results['epoch%d' % K][1],
                   best_results['epoch%d' % K][2]))


if __name__ == '__main__':
    main()
