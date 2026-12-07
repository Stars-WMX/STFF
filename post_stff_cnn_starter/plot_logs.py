"""Plot train loss and validation/probe delta from training_log.csv."""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--log', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    args=p.parse_args()
    with args.log.open(newline='', encoding='utf-8') as fh:
        rows=list(csv.DictReader(fh))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    steps=[]
    losses=[]
    for row in rows:
        if row['train_loss_mse']:
            steps.append(int(row['step']))
            losses.append(float(row['train_loss_mse']))
    if steps:
        fig,ax=plt.subplots(figsize=(7,4))
        ax.plot(steps,losses, marker='.')
        ax.set(xlabel='Training step',ylabel='Y-channel crop MSE',title='CNN training loss')
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.out_dir/'training_loss.png',dpi=150)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    has_data=False
    for key,label in [('val_delta_db','Paris validation'),('probe_delta_db','Animals probe')]:
        xs=[int(r['step']) for r in rows if r[key]]
        ys=[float(r[key]) for r in rows if r[key]]
        if xs:
            has_data=True
            ax.plot(xs,ys,marker='o',label=label)
    if has_data:
        ax.axhline(0,ls='--',lw=1)
        ax.set(xlabel='Training step',ylabel='ΔPSNR-Y (dB)',title='Post-CNN improvement vs STFF_L')
        ax.grid(True,alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out_dir/'validation_delta.png',dpi=150)
    plt.close(fig)
    print('Charts written to', args.out_dir)


if __name__=='__main__':
    main()
