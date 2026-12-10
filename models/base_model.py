from pathlib import Path
import torch

class BaseModel:

    def __init__(self, opt):
        self.opt = opt
        self.device = torch.device(opt.device)
        self.loss_names = []
        self.model_names = []
        self.optimizers = []

    def backward_loss(self, loss):
        (loss / self.opt.grad_accum).backward()

    def optimizers_step_integration(self):
        if self.opt.current_iteration % self.opt.grad_accum == 0:
            self.step()

    def step(self):
        torch.nn.utils.clip_grad_norm_(self.net_main.parameters(), self.opt.clip_norm)
        self.optimizer_main.step()
        self.optimizer_main.zero_grad(set_to_none=True)

    def save(self, path):
        if not self.net_basis.ready.item():
            return False
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({'main': self.net_main.state_dict(), 'basis': self.net_basis.state_dict(), 'config': vars(self.opt)}, path)
        return True

    def load(self, path):
        state = torch.load(path, map_location=self.device)
        self.net_main.load_state_dict(state['main'], strict=True)
        self.net_basis.load_state_dict(state['basis'], strict=True)
        if not self.net_basis.ready.item():
            raise RuntimeError('Cannot evaluate an uninitialized basis')

    def eval(self):
        self.net_main.eval()
        self.net_basis.eval()

    def train(self):
        self.net_main.train()
        self.net_basis.train()
