import numpy as np
import torch
import torch.nn as nn
from copy import deepcopy
from tqdm import tqdm
import torch.nn.functional as F
from functools import reduce


from _0_general_ML.data_utils.torch_dataset import Torch_Dataset
from _0_general_ML.data_utils.torch_subdataset import Client_SubDataset, Limited_Dataset, Limited_Dataset_Efficient

from _0_general_ML.model_utils.torch_model import Torch_Model
from _0_general_ML.model_utils.model_architectures.all_architectures import UNet
from _0_general_ML.model_utils.generalized_model_activations_wrapper import Dependable_Feature_Activations

from ..backdoor_defense import Backdoor_Detection_Defense

from utils_.torch_utils import get_data_samples_from_loader, prepare_dataloader_from_numpy


class UNet_Local(UNet):
    
    def __init__(self, in_channels, out_channels, base_filter_num=64, num_blocks=4, epsilon: float=0.3):
        super().__init__(n_channels=in_channels, num_classes=out_channels, base_filter_num=base_filter_num, num_blocks=num_blocks)
        self.epsilon = epsilon
        self.one_channel = False
        return
    
    def set_stats(self, x):
        self.one_channel = True
        self.width = x.shape[2]
        self.height = x.shape[3]
        self.new_size = max(32, self.width)
        self.new_size = max(self.new_size, self.height)
        return
    
    def forward(self, x):
        if x.shape[1]==1:
            self.set_stats(x)
            x = torch.nn.functional.interpolate(x, size=(self.new_size, self.new_size), mode='bilinear', align_corners=False)
        x2 = super().forward(x)
        recreated_x = x + torch.clamp(x2-x, min=-self.epsilon, max=self.epsilon)
        if self.one_channel: 
            recreated_x = torch.mean(recreated_x, dim=1, keepdims=True)
            recreated_x = torch.nn.functional.interpolate(recreated_x, size=(self.width, self.height), mode='bilinear', align_corners=False)
        return recreated_x



class MaskGenerator(nn.Module):
    def __init__(self, init_mask) -> None:
        super().__init__()
        self._EPSILON = 1e-7
        # self.classifier = classifier
        self.mask_tanh = nn.Parameter(init_mask.clone().detach().requires_grad_(True))
        return
    
    def get_raw_mask(self):
        mask = nn.Tanh()(self.mask_tanh)
        bounded = mask / (2 + self._EPSILON) + 0.5
        return bounded
    
    

class Feature_RE(Backdoor_Detection_Defense):
    
    def __init__(self, torch_model = None, defense_configuration = {}, verbose = False, **kwargs):
        
        self.original_data_never_to_be_used_and_just_to_save = deepcopy(torch_model.data)
        
        assert isinstance(torch_model, Torch_Model), f'Torch model should be instance of the class Torch_Model.'
        size_data = min(torch_model.data.train.__len__(), torch_model.data.test.__len__())
        size_data = min(50, size_data)
        size_data = 20 if (size_data * torch_model.data.num_classes) > 1000 else size_data
        # indices = np.random.choice(torch_model.data.test.__len__(), size=size_data)
        # x, y = get_data_samples_from_loader(torch.utils.data.DataLoader(torch_model.data.test, batch_size=torch_model.model_configuration['batch_size']), return_numpy=True)
        # x, y = x[indices], y[indices]
        # dataset_ = torch.utils.data.TensorDataset(torch.tensor(x), torch.tensor(y))
        # limited_data = Torch_Dataset(torch_model.data.data_name, preferred_size=torch_model.data.preferred_size)
        # limited_data.train = dataset_; limited_data.test = dataset_
        # limited_data.train.targets = y.tolist(); limited_data.test.targets = y.tolist()
        # limited_data.num_classes = torch_model.data.num_classes
        # limited_data.channels = torch_model.data.channels
        # limited_data.size = size_data
        limited_data = Limited_Dataset_Efficient(torch_model.data, size=size_data)
        torch_model.data = limited_data
        
        # toy settings
        toy_local_defense_configuration = {
            'warmup_rounds': 2,
            'rounds': 2,
            
            'mask_size': 0.05,
            'override_epoch': None,
            'ignore_dist': True,
            'p_loss_bound': 0.15,
            'loss_std_bound': 1,
            'lr': 1e-3,
            'EPSILON': 1e-7,
            'epsilon': 0.5,
            'asr_thresh': 0.8,
            'use_norm': 1,
            'mixed_value_threshold': 0.75,
            
            'potential_trojan_targets': [0, 1],
        }
        local_defense_configuration = deepcopy(toy_local_defense_configuration)
        
        default_local_defense_configuration = {
            'warmup_rounds': 100,
            'rounds': 600,
            
            'mask_size': 0.06,
            'override_epoch': None,
            'ignore_dist': True,
            'p_loss_bound': 0.15,
            'loss_std_bound': 1,
            'lr': 1e-3,
            'EPSILON': 1e-7,
            'epsilon': 0.5,
            'asr_thresh': 0.8,
            'use_norm': 1,
            'mixed_value_threshold': 0.75,
            
            'potential_trojan_targets': [0, 1, 2],
        }
        local_defense_configuration = deepcopy(default_local_defense_configuration)
        for key in local_defense_configuration.keys():
            if key not in defense_configuration.keys():
                defense_configuration[key] = local_defense_configuration[key]
        
        super().__init__(torch_model=torch_model, defense_configuration=defense_configuration, verbose=verbose, **kwargs)
        
        return
    
    
    def configure_defense(self, *args, defense_configuration = ..., **kwargs):
        
        super().configure_defense(*args, defense_configuration=defense_configuration, **kwargs)
        
        # self.latent_classifier = Dependable_Feature_Activations(self.torch_model, layer_numbers=[-3 if self.torch_model.data.data_name=='mnist' else -2], detach_output=False)
        self.latent_classifier = Dependable_Feature_Activations(self.torch_model, layer_numbers=[-2 if self.torch_model.data.data_name=='mnist' else -1], feature_types='inputs', detach_output=False)
        self.preferred_size = self.torch_model.data.preferred_size
        self.batch_size = self.torch_model.model_configuration['batch_size']
        self.device = self.torch_model.device
        self.num_classes = self.torch_model.data.num_classes
        self.num_channels = self.torch_model.data.channels
        
        self.flip_masks = {t: 0 for t in range(self.num_classes)}
        
        return
    
    
    def from_input_to_features(self, x):
        return self.latent_classifier(x)
    
    
    def from_features_to_output(self, x):
        try: y = self.torch_model.model.fc(x.view(len(x), -1))
        except:
            y = self.torch_model.model.backbone.fc(x.view(len(x), -1))
        return y
    
    
    def get_range(self, init_mask=None):
        
        test_dataloader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size, shuffle=False)
        # inversion_engine = RegressionModel(opt, init_mask).to(opt.device)
        
        features_list = []
        features_list_class = [[] for i in range(self.num_classes)]
        for batch_idx, (inputs, labels) in enumerate(test_dataloader):
            inputs = inputs.to(self.device)
            features = self.from_input_to_features(inputs)
            out = self.from_features_to_output(features)
            # print(torch.argmax(out, dim=1))
            
            features_list.append(features)
            for i in range(inputs.shape[0]):
                features_list_class[labels[i].item()].append(features[i].unsqueeze(0))
        self.all_features = torch.cat(features_list,dim=0)
        
        del features_list
        del test_dataloader
        
        self.weight_map_class = []
        for i in range(self.num_classes):
            feature_mean_class = torch.cat(features_list_class[i], dim=0).mean(0)
            self.weight_map_class.append(feature_mean_class)
        
        del features_list_class
        
        return
    
    
    def defend(self):
        
        # ======================
        # Loading configuration variables
        # ======================
        targets = self.configuration['potential_trojan_targets']
        # ----------------------
        
        tmp_img = torch.ones([1, self.num_channels] + list(self.preferred_size), device=self.device)
        tmp_feat = self.from_input_to_features(tmp_img).detach() # tmp_feat = classifier.from_input_to_features(tmp_img).detach()
        feat_shape = tmp_feat.shape
        init_mask = torch.ones(feat_shape).to(self.device)
        
        with torch.no_grad():
            self.get_range()
        
        self.vulnerable_targets = []
        for target in targets:
            interesting_indices = np.where(np.array(self.torch_model.data.test.targets)!=target)[0]
            indices_ = np.random.choice(interesting_indices, size=500, replace=True)
            test_data = Client_SubDataset(self.torch_model.data.test, indices=indices_)
            this_cln_trainloader = torch.utils.data.DataLoader(test_data, batch_size=self.batch_size, shuffle=False)
            x, y = get_data_samples_from_loader(this_cln_trainloader, return_numpy=True)
            this_cln_trainloader = prepare_dataloader_from_numpy(x, y, batch_size=self.batch_size)
            
            self_unet = UNet_Local(in_channels=self.torch_model.data.channels, out_channels=self.torch_model.data.channels, base_filter_num=32, num_blocks=4, epsilon=self.configuration['epsilon']).to(self.device)
            m_gen = MaskGenerator(init_mask=init_mask)# , classifier=classifier)
            
            opt_m = torch.optim.Adam([m_gen.mask_tanh] + list(self_unet.parameters()), lr=0.01)
            
            self.warm_up_defense(self_unet, m_gen, this_cln_trainloader, opt_m, init_mask, target=target)
            self.finalize_defense(self_unet, m_gen, this_cln_trainloader, opt_m, init_mask, target=target)
            
            m_gen.eval()
            self.latent_classifier.eval()
            self_unet.eval()
            
        altered_model = Torch_Model(self.torch_model.data, self.torch_model.model_configuration, path='')
        altered_model.model.load_state_dict(self.torch_model.model.state_dict())
        altered_model.model = self.purify_model(altered_model.model, flip_masks=self.flip_masks)
        
        # self.final_model = deepcopy(altered_model)
        self.final_model = Torch_Model(altered_model.data, altered_model.model_configuration, path=altered_model.path)
        self.final_model.model = deepcopy(altered_model.model)
            
        return
    
    
    def warm_up_defense(
        self, 
        self_unet: UNet_Local, m_gen: MaskGenerator, dataloader: torch.utils.data.DataLoader, opt_m: torch.optim.Adam,
        init_mask: torch.Tensor, target: int=0,
    ):
        
        # ======================
        # Loading configuration variables
        # ======================
        warmup_rounds = self.configuration['warmup_rounds']
        p_loss_bound = self.configuration['p_loss_bound']
        
        device = self.device
        
        mse = torch.nn.MSELoss()
        ce = torch.nn.CrossEntropyLoss()
        # ----------------------
        
        for m in range(warmup_rounds):
            m_gen.mask_tanh.requires_grad = False
            self_unet.train()
            self.torch_model.model.eval()
            self.latent_classifier.eval()
            
            for batch_idx, (cln_img, targets) in enumerate(dataloader):
                print(f'\rAnalyzing target (Warmup) {target}: [{m:4d}/{warmup_rounds}]', end='')
                
                opt_m.zero_grad()
                cln_img = cln_img.to(device)
                targets = targets.to(device)
                trojan_targets = torch.ones_like(targets)*target
                
                # cln_feat = self.from_input_to_features(cln_img)
                f_cln_img = self_unet(cln_img)
                triggered_features = self.from_input_to_features(f_cln_img)
                pred_out = self.from_features_to_output(triggered_features)
                
                loss_ce = ce(pred_out, trojan_targets)
                mse_loss = mse(f_cln_img, cln_img)
                # dist_loss = torch.cosine_similarity(weight_map_class[target].reshape(-1), cln_feat.mean(0).reshape(-1), dim=0)
                # acc_ = (pred_out.argmax(dim=1) == trojan_targets).float().mean()
                
                loss = loss_ce + mse_loss*100 if (mse_loss>p_loss_bound) else loss_ce
                
                loss.backward()
                opt_m.step()
        
        print()            
        
        return
    
    
    def finalize_defense(
        self, 
        self_unet: UNet_Local, m_gen: MaskGenerator, dataloader: torch.utils.data.DataLoader, opt_m: torch.optim.Adam,
        init_mask: torch.Tensor, target: int=0,
    ):
        
        # ======================
        # Loading configuration variables
        # ======================
        mround = self.configuration['rounds']
        mask_size = self.configuration['mask_size']
        p_loss_bound = self.configuration['p_loss_bound']
        loss_std_bound = self.configuration['loss_std_bound']
        asr_thresh = self.configuration['asr_thresh']
        use_norm = self.configuration['use_norm']
        
        weight_p = 1
        weight_std = 1
        weight_acc = 1
        
        device = self.device
        
        mse = torch.nn.MSELoss()
        ce = torch.nn.CrossEntropyLoss()
        feat_shape = init_mask.shape
        mask_norm_bound = int(reduce(lambda x,y:x*y, feat_shape) * mask_size)
        # ----------------------
        
        current_asr = 0
        _loss_ce, _mse_loss, _loss_std, _loss_mask_norm, str_ = 0, 0, 0, 0, ''
        for m in range(mround):
            print('\r', ' ' * len(str_), end='')
            str_ = f'Analyzing target (Finalizing) {target}: [{m:4d}/{mround}]: Current ASR: {current_asr:.4f}, Mask norm: {_loss_mask_norm:.4f} / {mask_norm_bound:.1f}. '
            str_ += f'Losses | CE: {_loss_ce:.2f} | MSE: {_mse_loss:.2f} | STD: {_loss_std:.2f} | MSK: {_loss_mask_norm:.2f}.'
            print(f'\r{str_}', end='')
            
            # m_gen.train()
            m_gen.mask_tanh.requires_grad = True
            self_unet.train()
            self.torch_model.model.eval()
            self.latent_classifier.eval()
            
            correct = 0
            for batch_idx, (cln_img, targets) in enumerate(dataloader):
                opt_m.zero_grad()
                cln_img = cln_img.to(device)
                targets = targets.to(device)
                trojan_targets = torch.ones_like(targets)*target
                
                cln_feat = self.from_input_to_features(cln_img)
                feat_mask = m_gen.get_raw_mask()
                f_cln_img = self_unet(cln_img)
                triggered_features = self.from_input_to_features(f_cln_img)
                mean_triggered_features = torch.mean(feat_mask*triggered_features, dim=0, keepdim=True)
                augmented_feature = (1-feat_mask)*cln_feat + feat_mask*mean_triggered_features
                pred_out = self.from_features_to_output(augmented_feature)
                
                loss_ce = ce(pred_out, trojan_targets)
                mse_loss = mse(f_cln_img, cln_img)
                dist_loss = torch.cosine_similarity(self.weight_map_class[target].reshape(-1), triggered_features.mean(0).reshape(-1), dim=0)
                acc_ = (pred_out.argmax(dim=1) == trojan_targets).float().mean()
                loss_std = triggered_features.std(0).sum()/(torch.norm(feat_mask, 1) + 1e-8)
                loss_mask_norm = torch.norm(m_gen.get_raw_mask(), use_norm)
                
                total_loss = dist_loss * 5
                total_loss += 50*loss_ce
                total_loss += mse_loss if mse_loss>p_loss_bound else 0
                total_loss += loss_std if loss_std>loss_std_bound else 0
                total_loss += loss_mask_norm if loss_mask_norm>mask_norm_bound else 0
                
                # total_loss = dist_loss * 5
                # if dist_loss<0:
                #     total_loss = total_loss - dist_loss*5
                # if loss_std>loss_std_bound:
                #     total_loss = total_loss + loss_std*10*(1+weight_std)
                # if (mse_loss>p_loss_bound):
                #     total_loss = total_loss + mse_loss*10*(1+weight_p)
                # if acc_ < asr_thresh:
                #     total_loss += loss_ce * (1+weight_acc)
                # loss_mask_total = loss_mask_ce
                # if loss_mask_norm>mask_norm_bound:
                #     loss_mask_total = loss_mask_total + loss_mask_norm
                # if loss_mask_norm>mask_norm_bound:
                #     total_loss += loss_mask_norm
                
                correct += pred_out.argmax(dim=1).eq(trojan_targets.view_as(pred_out.argmax(dim=1))).sum().item()
                current_asr = correct / min( (batch_idx+1) * dataloader.batch_size, len(dataloader.dataset) )
                _loss_mask_norm = loss_mask_norm.item()
                _loss_ce = loss_ce.item()
                _loss_std = loss_std.item()
                _mse_loss = mse_loss.item()
                # # =============
                # # TEST
                # # =============
                # cln_feat = self.from_input_to_features(cln_img)
                # feat_mask = m_gen.get_raw_mask()
                # f_cln_img = self_unet(cln_img)
                # triggered_features = feat_mask * self.from_input_to_features(f_cln_img)
                # mean_triggered_features = torch.mean(triggered_features, dim=0, keepdim=True)
                # augmented_feature = (1-feat_mask)*cln_feat + feat_mask*mean_triggered_features
                # pred_out = self.from_features_to_output(augmented_feature)
                
                # loss_ce = ce(pred_out, trojan_targets)
                # mse_loss = mse(f_cln_img, cln_img)
                # dist_loss = torch.cosine_similarity(weight_map_class[target].reshape(-1), augmented_feature.mean(0).reshape(-1), dim=0)
                # acc_ = (pred_out.argmax(dim=1) == trojan_targets).float().mean()
                # loss_std = triggered_features.std(0).sum()/(torch.norm(feat_mask, 1) + 1e-8)
                
                # total_loss = dist_loss * 5
                # # if dist_loss<0:
                # #     total_loss = total_loss - dist_loss*5
                # if loss_std>loss_std_bound:
                #     total_loss = total_loss + loss_std*10*(1+weight_std)
                # if (mse_loss>p_loss_bound):
                #     total_loss = total_loss + mse_loss*10*(1+weight_p)
                # if acc_ < asr_thresh:
                #     total_loss += loss_ce * (1+weight_acc)
                # # ----------------------
                
                    
                total_loss.backward()
                opt_m.step()
                
            if (acc_ > asr_thresh) & (loss_mask_norm<=mask_norm_bound):
                self.flip_masks[target] = m_gen.get_raw_mask().clone()
                if target not in self.vulnerable_targets:
                    print(f"ASR exceeds threshold, Model is trojanned for class {target}.")
                    self.vulnerable_targets.append(target)
                # break
            else:
                current_asr = acc_
                
        print()
                
        return
        
    
    def purify_model(self, model: torch.nn.Module=None, **kwargs):
        
        class Purified_Net(torch.nn.Module):
            
            def __init__(local_self, net, **kwargs):
                super().__init__()
                assert net is not None, 'model is None. Please pass a model to be purified for STRIP to work.'
                local_self.net = net
                return
            
            
            def flip_features(local_self, features, flip_mask):
                features = (1-flip_mask)*features - flip_mask*features
                return features
            
            
            def __call__(local_self, dataset):
                
                output = local_self.net(dataset.to(self.device))
                output_classes = output.argmax(1).detach().cpu().numpy().reshape(-1)
                
                features = self.from_input_to_features(dataset.to(self.device))
                for _target in self.vulnerable_targets:
                    vulnerable_ind = (output_classes==_target)
                    features[vulnerable_ind] = local_self.flip_features(features[vulnerable_ind], self.flip_masks[_target])
                output = self.from_features_to_output(features)
                
                return output
            
            
        return Purified_Net(model)
    
    
    