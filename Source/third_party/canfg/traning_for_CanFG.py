
# encoding: utf-8
import argparse
from data import CelebA
import torch.utils.data as data

import torch
import torchvision.utils as vutils
# todo
from CanFG import CanFG

import os

os.environ['CUDA_VISIBLE_DEVICES'] ='0'


class Progressbar():
    def __init__(self):
        self.p = None
    def __call__(self, iterable):
        from tqdm import tqdm
        self.p = tqdm(iterable)
        return self.p
    def say(self, **kwargs):
        if self.p is not None:
            self.p.set_postfix(**kwargs)



def parse(args=None):
    parser = argparse.ArgumentParser()
    # parser.add_argument('--data_path', default='/data_disk/wangtao/mymodel/data/img_align_celeba/', type=str)
    parser.add_argument('--data_path', default='/media/HDD1/wangtao/datatset/img_align_celeba/img_128_align/', type=str)

    parser.add_argument('--lambda_rec', type=float, default=100)
    parser.add_argument('--lambda_gp',  type=float, default=10.0)
    parser.add_argument('--lambda_id', type=float, default=0)
    parser.add_argument('--lambda_em', type=float, default=500)
    parser.add_argument('--lambda_lp', type=float, default=10)

    parser.add_argument('--mode', dest='mode', default='wgan', choices=['wgan', 'lsgan', 'dcgan'])
    parser.add_argument('--epochs', dest='epochs', type=int, default=125, help='# of epochs')
    parser.add_argument('--batch_size', dest='batch_size', type=int, default=64)# todo
    parser.add_argument('--lr', dest='lr', type=float, default=0.0002, help='learning rate')
    parser.add_argument('--beta1', dest='beta1', type=float, default=0.5)
    parser.add_argument('--beta2', dest='beta2', type=float, default=0.999)
    parser.add_argument('--n_d', dest='n_d', type=int, default=4, help='# of d updates per g update')

    parser.add_argument('--b_distribution', dest='b_distribution', default='none',
                        choices=['none', 'uniform', 'truncated_normal'])
    parser.add_argument('--n_samples', dest='n_samples', type=int, default=32 , help='# of sample images')
    parser.add_argument('--seed', type=int, default=85)
    parser.add_argument('--start_epoch', type=int, default=75)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--max_train_samples', type=int, default=None)
    parser.add_argument('--max_valid_samples', type=int, default=None)
    parser.add_argument('--remover_ckpt', type=str, default='premodels/anonymized_rec100_id_10_em_0_lp_0.pt')
    parser.add_argument('--ano_ckpt', type=str, default='premodels/anonymized_rec100_id_10_em_0_lp_0_G.pt')
    parser.add_argument('--no_ft', action='store_true', help='Disable fine-tuning initialization (w/o FT ablation)')
    parser.add_argument('--use_remover_loss', action='store_true', help='Use PID remover loss instead of data hiding (w/o DH ablation)')
    parser.add_argument('--save_dir', type=str, default='premodels')
    parser.add_argument('--sample_dir', type=str, default='test_images')
    parser.add_argument('--save_every', type=int, default=5, help='Save checkpoint every N epochs (always saves last epoch)')
    parser.add_argument('--shuffle', action='store_true', help='Shuffle training DataLoader')

    parser.add_argument('--gpu', dest='gpu', action='store_true',default=True)

    return parser.parse_args(args)

# seed_torch()
args = parse()
print(args)

args.lr_base = args.lr
args.betas = (args.beta1, args.beta2)

args.gpu = args.gpu and torch.cuda.is_available()
os.makedirs(args.save_dir, exist_ok=True)
os.makedirs(args.sample_dir, exist_ok=True)

train_dataset = CelebA(args.data_path, 'train', max_samples=args.max_train_samples)
valid_dataset = CelebA(args.data_path, 'valid', max_samples=args.max_valid_samples)
train_dataloader = data.DataLoader(
    train_dataset, batch_size=args.batch_size,
    shuffle=args.shuffle, drop_last=True, num_workers=args.num_workers,
    pin_memory=args.gpu, persistent_workers=(args.num_workers > 0)

)
valid_dataloader = data.DataLoader(
    valid_dataset, batch_size=args.n_samples,
    shuffle=False, drop_last=False, num_workers=args.num_workers,
    pin_memory=args.gpu, persistent_workers=(args.num_workers > 0)
)
print('Training images:', len(train_dataset), '/', 'Validating images:', len(valid_dataset))

CanFG = CanFG(args)
# todo 预训练模型
if not args.no_ft and args.remover_ckpt and os.path.exists(args.remover_ckpt):
    CanFG.load(args.remover_ckpt)


progressbar = Progressbar()


it = 0
it_per_epoch = max(1, len(train_dataset) // args.batch_size)

for epoch in range(args.start_epoch, args.epochs):
    lr = args.lr_base / (10 ** (epoch // 100))
    CanFG.set_lr(lr)

    for img_a in progressbar(train_dataloader):
        CanFG.train()
        img_a = img_a.cuda() if args.gpu else img_a
        #
        if (it + 1) % (args.n_d + 1) != 0:
            errD = CanFG.trainD(img_a)
        else:
            errG = CanFG.trainG(img_a)
            progressbar.say(epoch=epoch, iter=it + 1, d_loss=errD['d_loss'], g_loss=errG['sum_loss'],gr_loss=errG['gr_loss'],em_loss=errG['em_loss'],id_loss=errG['id_loss'])
        it += 1

    if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
        CanFG.save(os.path.join(args.save_dir, 'test_irse50_seed'+str(args.seed)+'_anonymized_'+str(args.lambda_rec)+'_id_'+str(args.lambda_id)+'_em_'+str(args.lambda_em)+'_lp_'+str(args.lambda_lp)+'.pt'))

    if epoch%1==0:

        CanFG.eval()
        with torch.no_grad():
            iter=0
            for img_a in valid_dataloader:
                img_a = img_a.cuda() if args.gpu else img_a
                samples = [img_a]
                img_fake=CanFG.G(img_a)
                img_ano = CanFG.Ano(img_a)
                samples.append(img_fake)
                samples.append(img_ano)
                samples = torch.cat(samples, dim=3)
                filename=os.path.join(args.sample_dir, 'test_irse50_seed'+str(args.seed)+'_'+'rec'+str(args.lambda_rec)+'_id_'+str(args.lambda_id)+'_em_'+str(args.lambda_em)+'_lp_'+str(args.lambda_lp)+'_'+ str(epoch) + '.jpg')

                vutils.save_image(samples, filename, nrow=1, normalize=True, value_range=(-1., 1.))
                break



