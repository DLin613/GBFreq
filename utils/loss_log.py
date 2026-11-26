import os


class LossLog:
    def __init__(self, log, batch_size, epochs, start_time, stage=0):
        self.log_record = log
        self.batch_size = batch_size
        self.epochs = epochs
        self.start_time = start_time
        self.stage = stage
        self._file = None

    def __call__(self, tqdm, total_loss, avg_loss, best_loss, loss_detail, epoch):
        self.log(tqdm, total_loss, avg_loss, best_loss, loss_detail, epoch)

    def log(self, tqdm, total_loss, avg_loss, best_loss, loss_detail, epoch):
        stage_prefix = f"S{self.stage} " if self.stage else ""
        tqdm.set_description(f"{stage_prefix}Epoch[{epoch}/{self.epochs}]")
        tqdm.set_postfix_str(
            f"total loss:{total_loss:.4f}, avg loss: {avg_loss:.4f}, best avg loss:{best_loss:.4f}")

        if self.log_record:
            # 句柄常开，避免每 iter open/write/close 的磁盘 I/O
            if self._file is None:
                os.makedirs('./detail_loss', exist_ok=True)
                self._file = open(f'./detail_loss/{self.start_time}_loss_detail.txt', 'a')

            content = ''.join(
                f"{key}:{value.item() / self.batch_size} "
                for key, value in loss_detail.items()
            )
            self._file.write(f'Epoch[{epoch}/{self.epochs}],avg loss detail[{content}]\n')
            self._file.flush()

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None
