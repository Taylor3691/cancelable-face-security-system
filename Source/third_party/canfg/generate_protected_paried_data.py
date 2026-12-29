
import argparse
import datetime
from test_data import CelebA_test
import torch.utils.data as data

import torch
import torchvision.utils as vutils
#todo
from CanFG import CanFG

import os

os.environ['CUDA_VISIBLE_DEVICES'] ='0'


def parse(args=None):
    parser = argparse.ArgumentParser()

    parser.add_argument('--img_size', dest='img_size', type=int, default=128)
    parser.add_argument('--lambda_rec', type=float, default=10)
    parser.add_argument('--lambda_gp',  type=float, default=10.0)
    parser.add_argument('--lambda_id', type=float, default=1)
    parser.add_argument('--lambda_em', type=float, default=10)
    parser.add_argument('--lambda_lp', type=float, default=1)

    parser.add_argument('--mode', dest='mode', default='wgan', choices=['wgan', 'lsgan', 'dcgan'])
    parser.add_argument('--epochs', dest='epochs', type=int, default=140, help='# of epochs')
    parser.add_argument('--batch_size', dest='batch_size', type=int, default=64)# todo
    parser.add_argument('--num_workers', dest='num_workers', type=int, default=0)
    parser.add_argument('--lr', dest='lr', type=float, default=0.0001, help='learning rate')
    parser.add_argument('--beta1', dest='beta1', type=float, default=0.5)
    parser.add_argument('--beta2', dest='beta2', type=float, default=0.999)
    parser.add_argument('--n_d', dest='n_d', type=int, default=4, help='# of d updates per g update')

    parser.add_argument('--b_distribution', dest='b_distribution', default='none',
                        choices=['none', 'uniform', 'truncated_normal'])
    parser.add_argument('--n_samples', dest='n_samples', type=int, default=1 , help='# of sample images')

    parser.add_argument('--save_interval', dest='save_interval', type=int, default=1000)
    parser.add_argument('--sample_interval', dest='sample_interval', type=int, default=1000)
    parser.add_argument('--gpu', dest='gpu', action='store_true',default=True)
    parser.add_argument('--multi_gpu', dest='multi_gpu', action='store_true')
    parser.add_argument('--pair_a', type=str, default='data/origian_protected_faces_pair/original_face')
    parser.add_argument('--pair_b', type=str, default='data/origian_protected_faces_pair/original_pair_face')
    parser.add_argument('--out_dir', type=str, default='data/CelebA')
    parser.add_argument('--ckpt', type=str, default='premodels/seed85_anonymized_100_id_0_em_500_lp_10.pt')
    parser.add_argument('--em_out', type=str, default='premodels/irse50_seed85_anonymized_100_id_0_em_500_lp_10_EM.pt')
    parser.add_argument('--seed', type=int, default=85)
    parser.add_argument('--experiment_name', dest='experiment_name',
                        default=datetime.datetime.now().strftime("%I:%M%p on %B %d, %Y"))
    return parser.parse_args(args)

args = parse()
print(args)
args.gpu = args.gpu and torch.cuda.is_available()

args.lr_base = args.lr
args.betas = (args.beta1, args.beta2)
#配对的数据（包括相同身份和不同身份）#

valid_dataset = CelebA_test(args.pair_a, args.pair_b)
valid_dataloader = data.DataLoader(
    valid_dataset, batch_size=args.n_samples, num_workers=args.num_workers,
    shuffle=False, drop_last=False
)

CanFG = CanFG(args)
CanFG.load(args.ckpt)

out_a = os.path.join(args.out_dir, 'protected_A')
out_b = os.path.join(args.out_dir, 'protected_AA')
os.makedirs(out_a, exist_ok=True)
os.makedirs(out_b, exist_ok=True)

if args.em_out:
    os.makedirs(os.path.dirname(args.em_out) or '.', exist_ok=True)
    torch.save(CanFG.EM.state_dict(), args.em_out)
CanFG.eval()
with torch.no_grad():
    for img_1,img_2,name in valid_dataloader:
        img_1 = img_1.cuda() if args.gpu else img_1
        img_2 = img_2.cuda() if args.gpu else img_2
        img_1=CanFG.G(img_1)
        img_2 = CanFG.G(img_2)
        names=os.path.splitext(name[0])[0]+'.png'
        filename1=os.path.join(out_a, names)
        filename2 = os.path.join(out_b, names)
        print(filename1)

        vutils.save_image(img_1, filename1, nrow=1, normalize=True, value_range=(-1., 1.))
        vutils.save_image(img_2, filename2, nrow=1, normalize=True, value_range=(-1., 1.))



