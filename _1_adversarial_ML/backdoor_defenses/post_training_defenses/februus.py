import torch
import numpy as np
from copy import deepcopy


from _0_general_ML.model_utils.torch_model import Torch_Model
from _0_general_ML.model_utils.model_architectures.all_architectures import UNet, UNet_MNIST

from _0_general_ML.data_utils.torch_subdataset import Client_SubDataset, Limited_Dataset, Limited_Dataset_Efficient

from ...adversarial_attacks.adversarial_attack import Adversarial_Attack

from ...backdoor_attacks.simple_backdoor import Simple_Backdoor
from .backdoor_defense import Backdoor_Detection_Defense

from utils_.torch_utils import get_data_samples_from_loader, prepare_dataloader_from_numpy, get_outputs
from utils_.general_utils import normalize
from utils_.visual_utils import show_image_grid



class Get_Gradients(Adversarial_Attack):
    
    def __init__(
        self, model: Torch_Model, loss='crossentropy', loss_functions: dict={},
        input_mask=None, output_mask=None,
        verbose: bool=True
    ):
        
        super().__init__(model, loss, loss_functions, input_mask, output_mask, verbose)
        
        return
    
    
    def get_gradients(
        self,
        x_input, y_input,
        epsilon=0.1, targeted=False,
        pre_str: str=''
    ):
        
        x_perturbation = np.zeros_like(x_input)
        
        n_batches = int(len(x_input) // self.batch_size)
        n_batches += 1 if (n_batches*self.batch_size)<len(x_input) else 0
    
        x_delta = []
        for i in range(n_batches):
            self.print_out(f'\r{pre_str} | Running batch: {i+1}/{n_batches}', end='')
            _x_delta = self.step(
                x_input[i*self.batch_size:(i+1)*self.batch_size], y_input[i*self.batch_size:(i+1)*self.batch_size],
                x_perturbation[i*self.batch_size:(i+1)*self.batch_size], epsilon=epsilon, targeted=targeted
            )
            x_delta.append(_x_delta)
    
        grads = torch.cat(x_delta, dim=0)
        
        return grads.numpy()



class Februus(Backdoor_Detection_Defense):
    
    def __init__(self, torch_model: Torch_Model=None, defense_configuration: dict={}, **kwargs):
        
        self.original_data_never_to_be_used_and_just_to_save = deepcopy(torch_model.data)
        
        assert isinstance(torch_model, Torch_Model), f'Torch model should be instance of the class Torch_Model.'
        size_data = min(torch_model.data.train.__len__(), torch_model.data.test.__len__())
        size_data = min(50, size_data)
        size_data = 20 if (size_data * torch_model.data.num_classes) > 1000 else size_data
        limited_data = Limited_Dataset_Efficient(torch_model.data, size=size_data)
        torch_model.data = limited_data
        
        self.grader = Get_Gradients(torch_model)
        
        super().__init__(torch_model, defense_configuration, **kwargs)
        
        return
    
    
    def configure_defense(self, *args, defense_configuration: dict={}, **kwargs):
        
        default_configuration = {
            'diffusion_batch_size': 32,
            'diffusion_iterations': 5
        }
        for key in default_configuration.keys():
            if key not in defense_configuration.keys():
                defense_configuration[key] = default_configuration[key]
        
        super().configure_defense(*args, defense_configuration=defense_configuration, **kwargs)
        
        self.diffusion_batch_size = self.configuration['diffusion_batch_size']
        self.means = self.torch_model.data.data_means
        self.stds = self.torch_model.data.data_stds
        self.device = self.torch_model.device
        self.batch_size = self.torch_model.model_configuration['batch_size']
        self.num_channels = self.torch_model.data.channels
        self.num_channels = 3 if self.num_channels is None else self.num_channels
        
        # =====================================
        # Train autoencoder
        # =====================================
        num_classes_local = 3
        cln_trainloader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size)
        
        self.ae = UNet(n_channels=self.num_channels, num_classes=num_classes_local, base_filter_num=32, num_blocks=4).to(self.device)
        if self.num_channels == 1:
            self.ae = UNet_MNIST(out_channel=num_classes_local, in_channels=self.num_channels).to(self.device)
        opt_g = torch.optim.Adam(self.ae.parameters(), lr=1e-3)
        mse = torch.nn.MSELoss()
        
        for p in range(50):
            self.ae.train()
            
            gen_loss = 0
            for batch_idx, (cln_img, targets) in enumerate(cln_trainloader):
                str_ = f'Pretraining Generator, '
                str_ += f'epoch: {p:d}, loss: {gen_loss/(batch_idx+1):.4f}'
                print(f'\r{str_}', end='')
        
                cln_img = cln_img.to(self.device)
                gen_img = self.ae(cln_img)
                loss = mse(cln_img, gen_img)
                
                opt_g.zero_grad()
                loss.backward()
                opt_g.step()

                gen_loss += loss.item()
        print()
        
        # self.ae.to('cpu')
        # =====================================
        
        return
    
    
    def defend(self, *args, **kwargs):
        
        self.original_size = self.torch_model.data.preferred_size
        if isinstance(self.original_size, int):
            self.original_size = (self.original_size, self.original_size)
        
        self.intermediate_size = np.ceil(np.log2(self.original_size[0])).astype('int')
        self.intermediate_size = (self.intermediate_size, self.intermediate_size)
        
        self.final_model = self.torch_model
        
        return
    
    
    def denormalize(self, inputs):
        return (inputs * torch.tensor(self.stds).reshape(1, -1, 1, 1)) + torch.tensor(self.means).reshape(1, -1, 1, 1)
    def renormalize(self, inputs):
        return (inputs - torch.tensor(self.means).reshape(1, -1, 1, 1)) / torch.tensor(self.stds).reshape(1, -1, 1, 1)
    
    
    def purify_input(self, x, grad_mask):
        
        input_imgs = x * (1-grad_mask)
        
        dl = prepare_dataloader_from_numpy(input_imgs, input_imgs, batch_size=self.batch_size)
        recon = get_outputs(self.ae, dl, return_numpy=True)
        recon = np.clip(recon, np.min(x), np.max(x))
        
        recon_in = []
        for i in range(input_imgs.shape[1]):
            recon_in_ch = input_imgs[:, i:i+1]
            recon_ch = recon[:, i:i+1]
            recon_in_ch[grad_mask==1] = recon_ch[grad_mask==1]
            recon_in.append(recon_in_ch)
        recon_in = np.concatenate(recon_in, axis=1)
        
        return recon_in
    
    
    def batch_wise_purify(self, x: np.ndarray):
        
        x = x.numpy()
        y, _ = self.torch_model.predict(prepare_dataloader_from_numpy(x, x, batch_size=self.torch_model.model_configuration['batch_size']))
        y = np.argmax(y.detach().cpu().numpy(), axis=1)
        
        # ===================================
        # Prepare mask for diffusion model using gradients
        # ===================================
        grads = self.grader.get_gradients(self.denormalize(torch.tensor(x)).numpy(), y)   # Assuming you have a method to get gradients
        grads = np.mean(grads, axis=1, keepdims=True)  # Average over channels if needed
        
        # mask 20% of the pixels with the highest gradient values
        indices_percent = 0.01
        num_indices = int(self.original_size[0] * self.original_size[1] * indices_percent) + 1
        grad_mask = np.zeros_like(grads)
        for i in range(grads.shape[0]):
            top_indices = np.argsort(grads[i].flatten())[-num_indices:]  # Get indices of top num_indices values
            grad_mask[i].flat[top_indices] = 1  # Set those indices to 1 in the mask
        grad_mask = grad_mask.astype(np.float32)
        
        # ===================================
        
        # check channels
        # channels = 3
        # if x.shape[1]==1:
        #     channels = 1
        #     x = np.concatenate([x, x, x], axis=1)
        # x = self.desize_transform(torch.tensor(x)).numpy()
        
        num_batches = len(x) // self.diffusion_batch_size
        num_batches += 1 if self.diffusion_batch_size*num_batches<len(x) else 0
        purified_xs = []
        for i in range(num_batches):
            print(f'\rPurifying: {i+1}/{num_batches}.', end='')
            purified_batch = self.purify_input(
                x.astype(np.float32)[i*self.diffusion_batch_size:(i+1)*self.diffusion_batch_size],
                grad_mask[i*self.diffusion_batch_size:(i+1)*self.diffusion_batch_size]
            )
            purified_xs.append(purified_batch)
        purified_xs = np.concatenate(purified_xs, axis=0)
    
        # print(x.shape, purified_xs.shape)
        # from utils_.visual_utils import show_image_grid
        # show_image_grid(x[:5], n_rows=1, n_cols=5, channels_first=True)
        # show_image_grid(purified_xs[:5], n_rows=1, n_cols=5, channels_first=True)
        # if channels==1:
        #     print(f'Returning 1 channel.')
        #     return np.mean(purified_xs, axis=1, keepdims=True)
        
        return purified_xs
    
    
    def evaluate(self, data_in: Simple_Backdoor, *args, number_of_items: int=100, **kwargs):
        
        def get_diff(dl_before, dl_after):
            b_pred, b_y = self.torch_model.predict(dl_before); b_pred = np.argmax(b_pred.detach().cpu().numpy(), axis=1)
            a_pred, a_y = self.torch_model.predict(dl_after); a_pred = np.argmax(a_pred.detach().cpu().numpy(), axis=1)
            return np.mean(b_pred!=a_pred)
            
        bs = self.torch_model.model_configuration['batch_size']
        clean_dataloader = torch.utils.data.DataLoader(data_in.test, batch_size=self.torch_model.model_configuration['batch_size'], shuffle=False)
        poisoned_dataloader = torch.utils.data.DataLoader(data_in.poisoned_test, batch_size=self.torch_model.model_configuration['batch_size'], shuffle=False)
        
        _cx, cy = get_data_samples_from_loader(clean_dataloader, size=number_of_items)
        clean_dataloader = prepare_dataloader_from_numpy(_cx, cy, batch_size=bs)
        cx = self.batch_wise_purify(_cx)
        cdl = prepare_dataloader_from_numpy(cx, cy, batch_size=bs)
        
        _px, py = get_data_samples_from_loader(poisoned_dataloader, size=number_of_items)
        poisoned_dataloader = prepare_dataloader_from_numpy(_px, py, batch_size=bs)
        px = self.batch_wise_purify(_px)
        pdl = prepare_dataloader_from_numpy(px, py, batch_size=bs)
        
        loss_clean, acc_clean, _ = self.torch_model.test_shot(cdl); print()
        # loss_poisoned, acc_poisoned, _ = self.torch_model.test_shot(pdl)
        px, py = get_data_samples_from_loader(poisoned_dataloader, size=number_of_items, return_numpy=True)
        cx, cy = get_data_samples_from_loader(clean_dataloader, size=number_of_items, return_numpy=True)
        new_pdl = prepare_dataloader_from_numpy(px, cy, batch_size=self.torch_model.model_configuration['batch_size'])
        loss_poisoned, acc_poisoned, _ = self.final_model.test_shot(new_pdl)
        
        # # Adding FAR and FRRs
        frr = get_diff(clean_dataloader, cdl)
        far = 1-get_diff(poisoned_dataloader, pdl)
        # frr, far = self.get_frr_far(cdl, pdl)
        
        return (loss_clean, acc_clean), (loss_poisoned, acc_poisoned), (frr, far)
    
    