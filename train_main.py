import torch
import json
import numpy as np
# import parser
from utils.predictors.loss import Poly1CrossEntropyLoss
from trainers.train_TimeHalu import train_TimeHalu
# from models.TimeHalu import TimeHalu
from models.Time_series import TimeHalu
from models.Maskmodel import MaskGenerator
from models.encoders.transformer_simple import TransformerMVTS
from utils.data import process_Synth
from utils.predictors import eval_mvts_transformer
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, f1_score, accuracy_score
from utils.predictors import eval_mvts_transformer
import argparse
import os, random
from transformers import AutoModel

from hallucination_data.resource_paths import diffusion_checkpoint




def reduce_mean_only(x, out_dim=512):
    last_dim = x.shape[-1]
    assert last_dim % out_dim == 0
    group_size = last_dim // out_dim
    return x.reshape(*x.shape[:-1], out_dim, group_size).mean(dim=-1)

@torch.no_grad()
def token_ids_to_embeddings(token_ids, model):
    embedding_layer = model.get_input_embeddings().to(token_ids.device)
    token_ids = torch.as_tensor(token_ids).long()
    flat_embedding = embedding_layer(token_ids).to(token_ids.device)
    return  flat_embedding

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True
def get_args():
    parser = argparse.ArgumentParser(description='Training Arguments for TimeHalu Model')
    
    # Training hyperparameters
    parser.add_argument('--num_epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Training batch size')#@32
    parser.add_argument('--lr', type=float, default= 2e-4, help='Learning rate')
    parser.add_argument('--patience', type=int, default=20, help='Early stopping patience')
    parser.add_argument('--traj_weight', type=float, default=0.1, help='Weight for trajectory preservation loss') # best 0.1
    parser.add_argument('--traj_eta', type=float, default=0.5, help='Weight for trajectory direction consistency')
    parser.add_argument('--num_channels', type=int, default=48, help='Number of channels for the semantic-temporal hallucination detector')

    # Model architecture parameters
    parser.add_argument('--num_classes', type=int, default=2, help='Number of output classes')
    parser.add_argument('--embedding_dim', type=int, default=4096, help='Dimension of the embedding layer,llada:4096-512,dream:3584-448')
    parser.add_argument('--LLM', type=str, default='dream', help='Model type, either llada or dream')


    
    # Dataset and task parameters
    parser.add_argument('--dataset', type=str, default='triviaqa', 
                        choices=['triviaqa', 'hotpotqa', 'commonsenseqa'], help='Dataset name')
    parser.add_argument('--task', type=str, default='entropy', 
                        choices=['entropy', 'emb'], help='Task type')
    parser.add_argument('--gen_length', type=int, default=64, help='Llada Generation length')
    
    # Save path
    parser.add_argument('--save_path', type=str, default='./weights/timehalu_best.pt', 
                        help='Path to save the best model')
    
    # Additional useful arguments
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--device', type=str, default='cuda', 
                        choices=['cuda', 'cpu'], help='Device to use for training')
    parser.add_argument('--log_interval', type=int, default=10, 
                        help='How many batches to wait before logging training status')
    
    return parser.parse_args()

def main():
    # Training hyperparameters from arguments
    args = get_args()
    num_epochs = args.num_epochs
    batch_size = args.batch_size
    lr = args.lr
    patience = args.patience
    setup_seed(args.seed)

    
    num_classes = args.num_classes
    embedding_dim = args.embedding_dim
    dataset = args.dataset
    task = args.task
    model = "Instruct" # Default for our project
    gen_length = args.gen_length     # Standard for our traces
    
    save_path = f"./weights/timehalu_{dataset}_{task}.pt"
    os.makedirs("./weights", exist_ok=True)


    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tokenizer = AutoModel.from_pretrained(
            diffusion_checkpoint(args.LLM),
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        ).to("cpu").eval()

    base_path = f'/home/projects/DLLM/data_{args.LLM}/proceed_data/{dataset}_{model}_{gen_length}/'
    name = "split=3:embedding_index.pt"
    D = process_Synth(split_no = name, device = device, base_path = base_path)
    train_loader = torch.utils.data.DataLoader(D['train_loader'], batch_size = batch_size, shuffle = True)

    val, test = D['val'], D['test']
    model = TimeHalu(
                    task = task,
                    d_inp = val[0].shape[-1],
                    embedding_dim = embedding_dim,
                    traj_weight = args.traj_weight,
                    traj_eta = args.traj_eta,
                    num_channels = args.num_channels
                ).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr = lr, weight_decay = 0.1)

    trained_model = train_TimeHalu(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_tuple=val,
        test_tuple=test,
        num_epochs=num_epochs,
        save_path=save_path,
        optimizer=optimizer,
        early_stopping=True,
        use_scheduler=True,
        patience=patience,
        embedding_dim=embedding_dim
    )


    model.load_state_dict(torch.load(save_path, weights_only=True))
    model.to(device)
    model.eval()
    with torch.no_grad():
        X, times, y,embedding = test
        embedding = token_ids_to_embeddings(embedding,tokenizer)
        embedding = reduce_mean_only(embedding, out_dim=embedding_dim)
        out = trained_model(X, times, y,embedding, captum_input=False)
        pred = out['y_all']
        y_true = y.cpu().numpy()
        y_halu = 1 - y_true
        y_logits = pred.detach().cpu().numpy()
        y_prob = torch.softmax(pred, dim=1).detach().cpu().numpy()

        # ACC
        test_acc = accuracy_score(y_true, y_logits.argmax(axis=1))

        # AUROC with hallucination as the positive class.
        test_auc = roc_auc_score(y_halu, y_prob[:, 0])

        # TPR@low FPR
        fpr, tpr, thresholds = roc_curve(y_halu, y_prob[:, 0])

        target_fpr = 0.01  
        idx = np.argmin(np.abs(fpr - target_fpr))
        tpr_at_low_fpr = tpr[idx]
        #F1
        prec, rec, thr = precision_recall_curve(y_halu, y_prob[:, 0])
        f1s = 2 * prec * rec / (prec + rec + 1e-12)
        best_idx = f1s.argmax()
        best_thresh = thr[best_idx] if best_idx < len(thr) else 0.5
        y_pred_best = (y_prob[:, 0] >= best_thresh).astype(int)
        test_f1 = f1_score(y_halu, y_pred_best)


        
        
    print('Test AUROC: {:.4f}'.format(test_auc))
  
    
            
if __name__ == "__main__":
    '''
    0 = hallucinated, 1 = non-hallucinated
    '''
    main()
