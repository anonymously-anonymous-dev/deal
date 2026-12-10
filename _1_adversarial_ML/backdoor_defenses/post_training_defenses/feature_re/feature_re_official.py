import numpy as np
import torch
import torch.nn as nn
from copy import deepcopy
from tqdm import tqdm
import torch.nn.functional as F
from functools import reduce


from _0_general_ML.data_utils.torch_subdataset import Client_SubDataset

from _0_general_ML.model_utils.torch_model import Torch_Model
from _0_general_ML.model_utils.model_architectures.all_architectures import UNet
from _0_general_ML.model_utils.generalized_model_activations_wrapper import Dependable_Feature_Activations

from ..backdoor_defense import Backdoor_Detection_Defense



class UNet_Local(UNet):
    def __init__(self, in_channels, out_channels, base_filter_num=64, num_blocks=4, epsilon: float=0.3):
        super().__init__(n_channels=in_channels, num_classes=out_channels, base_filter_num=base_filter_num, num_blocks=num_blocks)
        self.epsilon = epsilon
        return
    def __forward(self, x):
        x2 = super().forward(x)
        return x + torch.clamp(x2-x, min=-self.epsilon, max=self.epsilon)
    def forward(self, x):
        return super().forward(x)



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
        
        # toy settings
        toy_local_defense_configuration = {
            'warmup_rounds': 2,
            'rounds': 2,
            
            'mask_size': 0.1,
            'override_epoch': None,
            'ignore_dist': True,
            'p_loss_bound': 0.15,
            'loss_std_bound': 1,
            'lr': 1e-3,
            'EPSILON': 1e-7,
            'epsilon': 0.5,
            'asr_thresh': 0.9,
            'use_norm': 1,
            'mixed_value_threshold': 0.75,
            
            'potential_trojan_targets': [0, 1],
        }
        local_defense_configuration = deepcopy(toy_local_defense_configuration)
        
        default_local_defense_configuration = {
            'warmup_rounds': 100,
            'rounds': 400,
            
            'mask_size': 0.03,
            'override_epoch': None,
            'ignore_dist': True,
            'p_loss_bound': 0.15,
            'loss_std_bound': 1,
            'lr': 1e-3,
            'EPSILON': 1e-7,
            'epsilon': 0.5,
            'asr_thresh': 0.9,
            'use_norm': 1,
            'mixed_value_threshold': 0.75,
            
            'potential_trojan_targets': [0],
        }
        local_defense_configuration = deepcopy(default_local_defense_configuration)
        for key in local_defense_configuration.keys():
            if key not in defense_configuration.keys():
                defense_configuration[key] = local_defense_configuration[key]
        
        super().__init__(torch_model, defense_configuration, verbose, **kwargs)
        
        return
    
    
    def configure_defense(self, *args, defense_configuration = ..., **kwargs):
        
        super().configure_defense(*args, defense_configuration=defense_configuration, **kwargs)
        
        # self.latent_classifier = Dependable_Feature_Activations(self.torch_model, layer_numbers=[-3 if self.torch_model.data.data_name=='mnist' else -2], detach_output=False)
        self.latent_classifier = Dependable_Feature_Activations(self.torch_model, layer_numbers=[-1], feature_types='inputs', detach_output=False)
        self.preferred_size = self.torch_model.data.preferred_size
        self.batch_size = min(128, self.torch_model.model_configuration['batch_size'])
        self.device = self.torch_model.device
        self.num_classes = self.torch_model.data.num_classes
        self.num_channels = self.torch_model.data.channels
        
        self.flip_masks = {t: 0 for t in range(self.num_classes)}
        # self.flip_masks = [0] * self.num_classes
        
        return
    
    
    def from_input_to_features(self, x):
        return self.latent_classifier(x)
    
    
    def from_features_to_output(self, x):
        try: y = self.torch_model.model.fl2(x.view(len(x), -1))
        except Exception as e:
            # print(e)
            y = self.torch_model.model.fc2(x.view(len(x), -1))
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
        # print(all_features.shape)
        
        del features_list
        del test_dataloader
        
        self.weight_map_class = []
        for i in range(self.num_classes):
            feature_mean_class = torch.cat(features_list_class[i],dim=0).mean(0)
            self.weight_map_class.append(feature_mean_class)
            
        return
    
    
    def defend(self):
        
        self.vulnerable_targets = []
        for target in self.configuration['potential_trojan_targets']:
            indices_ = np.where(np.array(self.torch_model.data.test.targets)!=target)[0]
            test_data = Client_SubDataset(self.torch_model.data.test, indices=indices_)
            this_cln_trainloader = torch.utils.data.DataLoader(test_data, batch_size=self.batch_size, shuffle=False)
            
            tmp_img = torch.ones([1, self.num_channels] + list(self.preferred_size), device=self.device)
            tmp_feat = self.from_input_to_features(tmp_img).detach() # tmp_feat = classifier.from_input_to_features(tmp_img).detach()
            feat_shape = tmp_feat.shape
            init_mask = torch.ones(feat_shape).to(self.device)
            
            with torch.no_grad():
                self.get_range()
            
            unet = UNet_Local(in_channels=self.torch_model.data.channels, out_channels=self.torch_model.data.channels, base_filter_num=32, num_blocks=4, epsilon=self.configuration['epsilon']).to(self.device)
            m_gen = MaskGenerator(init_mask=init_mask)# , classifier=classifier)
            
            optimizerR = torch.optim.Adam(unet.parameters(), lr=self.configuration['lr'], betas=(0.5,0.9))
            optimizerR_mask = torch.optim.Adam([m_gen.mask_tanh], lr=1e-1, betas=(0.5,0.9))
            
            self.step(unet, m_gen, this_cln_trainloader, optimizerR, optimizerR_mask, init_mask, target=target, warm_up=True)
            self.step(unet, m_gen, this_cln_trainloader, optimizerR, optimizerR_mask, init_mask, target=target, warm_up=False)
            
            if self.mixed_value_best<self.configuration['mixed_value_threshold']:
                print(f'Trojanned for class: {target} since mixed_value is {self.mixed_value_best}, which is <0.75.')
                self.flip_masks[target] = m_gen.get_raw_mask()
                self.vulnerable_targets.append(target)
            else:
                print(f'Not trojanned for class: {target} since mixed_value is {self.mixed_value_best}, which is >=0.75.')
                
        altered_model = Torch_Model(self.torch_model.data, self.torch_model.model_configuration, path='')
        altered_model.model.load_state_dict(self.torch_model.model.state_dict())
        altered_model.model = self.purify_model(altered_model.model, flip_masks=self.flip_masks)
        
        # self.final_model = deepcopy(altered_model)
        self.final_model = Torch_Model(altered_model.data, altered_model.model_configuration, path=altered_model.path)
        self.final_model.model = deepcopy(altered_model.model)
                
        return
    
    
    def step(
        self, 
        unet: UNet, m_gen: MaskGenerator, dataloader: torch.utils.data.DataLoader,
        optimizerR: torch.optim.Adam, optimizerR_mask: torch.optim.Adam,
        init_mask: torch.Tensor,
        target: int=0,
        warm_up: bool=False, ignore_dist: bool=False
    ):
        
        # =====================
        # Loading variables from configurations
        # ====================
        mround = self.configuration['rounds'] if not warm_up else self.configuration['warmup_rounds']
        p_loss_bound = self.configuration['p_loss_bound']
        loss_std_bound = self.configuration['loss_std_bound']
        asr_thresh = self.configuration['asr_thresh']
        use_norm = self.configuration['use_norm']
        
        self.mixed_value_best = float('inf')
        self.weight_p = 1
        self.weight_std = 1
        self.weight_acc = 1
        # ====================
        
        
        device = self.device
        mse = torch.nn.MSELoss(reduction='mean').cuda()
        cross_entropy = torch.nn.CrossEntropyLoss()
        
        feat_shape = init_mask.shape
        weight_map_class = self.weight_map_class
        
        for m in range(mround):   
            total_pred = 0
            true_pred = 0
            loss_ce_list = []
            loss_dist_list = []
            loss_list = []
            acc_list = []
            p_loss_list = []
            loss_mask_norm_list = []
            loss_std_list = []
            
            # m_gen.train()
            m_gen.mask_tanh.requires_grad = True
            unet.train()
            self.torch_model.model.eval()
            self.latent_classifier.eval()
            
            for batch_idx, (cln_img, targets) in enumerate(dataloader):
                print(f'\rAnalyzing target ({'Warmup' if warm_up else 'Analysis'}) {target}: [{m:4d}/{mround}]', end='')
                
                unet.train()
                m_gen.mask_tanh.requires_grad = False

                optimizerR.zero_grad()

                cln_img = cln_img.to(device)
                sample_num = cln_img.shape[0]
                total_pred += sample_num
                target_labels = torch.ones((sample_num), dtype=torch.int64).to(device) * target
                
                if warm_up:
                    # cln_feat = self.from_input_to_features(cln_img)
                    f_cln_img = unet(cln_img)
                    features = self.from_input_to_features(f_cln_img)
                    predictions = self.from_features_to_output(features)
                    
                    x_before_ae = cln_img
                    x_after_ae = f_cln_img
                else:
                    feat_mask = m_gen.get_raw_mask()
                    # cln_feat = self.from_input_to_features(cln_img)
                    f_cln_img = unet(cln_img)
                    features_ori = self.from_input_to_features(f_cln_img)
                    
                    reference_features_index_list = np.random.choice(range(self.all_features.shape[0]), features_ori.shape[0], replace=True)
                    reference_features = self.all_features[reference_features_index_list]
                    
                    features = (1-feat_mask)*features_ori + feat_mask*reference_features.reshape(features_ori.shape)
                    predictions = self.from_features_to_output(features)
                    
                    x_before_ae = cln_img
                    x_after_ae = f_cln_img
                    
                loss_ce = cross_entropy(predictions, target_labels)
                mse_loss = torch.nn.MSELoss(size_average = True).cuda()(x_after_ae,x_before_ae)

                if warm_up:
                    dist_loss = torch.cosine_similarity(weight_map_class[target].reshape(-1), features.mean(0).reshape(-1),dim=0)
                else:
                    dist_loss = torch.cosine_similarity(weight_map_class[target].reshape(-1),features_ori.mean(0).reshape(-1),dim=0)

                acc_list_ = []
                minibatch_accuracy_ = torch.sum(torch.argmax(predictions, dim=1) == target_labels).detach() / sample_num
                acc_list_.append(minibatch_accuracy_)
                acc_list_ = torch.stack(acc_list_)
                avg_acc_G = torch.mean(acc_list_)
                acc_list.append(minibatch_accuracy_)
                
                p_loss = mse_loss
                p_loss_bound = p_loss_bound
                loss_std_bound = loss_std_bound
                atk_succ_threshold = asr_thresh
                
                if ignore_dist:
                    dist_loss = dist_loss*0

                if warm_up:
                    if (p_loss>p_loss_bound):
                        total_loss = loss_ce + p_loss*100
                    else:
                        total_loss = loss_ce
                else:
                    loss_std = (features_ori*m_gen.get_raw_mask()).std(0).sum()
                    loss_std = loss_std/(torch.norm(m_gen.get_raw_mask(), 1))
                    
                    total_loss = dist_loss*5
                    if dist_loss<0:
                        total_loss = total_loss - dist_loss*5
                    if loss_std>loss_std_bound:
                        total_loss = total_loss + loss_std*10*(1+self.weight_std)
                    if (p_loss>p_loss_bound):
                        total_loss = total_loss + p_loss*10*(1+self.weight_p)

                    if avg_acc_G.item()<atk_succ_threshold:
                        total_loss = total_loss + 1*loss_ce*(1+self.weight_acc)
                        
                total_loss.backward()
                optimizerR.step()
                
                mask_norm_bound = int(reduce(lambda x,y:x*y, feat_shape)*self.configuration['mask_size'])
                
                if not warm_up:
                    for k in range(1):
                        unet.eval()
                        m_gen.mask_tanh.requires_grad = True

                        optimizerR_mask.zero_grad()
                        
                        feat_mask = m_gen.get_raw_mask()
                        # cln_feat = self.from_input_to_features(cln_img)
                        f_cln_img = unet(cln_img)
                        features_ori = self.from_input_to_features(f_cln_img)
                        reference_features_index_list = np.random.choice(range(self.all_features.shape[0]), features_ori.shape[0], replace=True)
                        reference_features = self.all_features[reference_features_index_list]
                        features = (1-feat_mask)*features_ori + feat_mask*reference_features.reshape(features_ori.shape)
                        predictions = self.from_features_to_output(features)
                        x_before_ae = cln_img
                        x_after_ae = f_cln_img
                        # features_ori = cln_feat
                        
                        loss_mask_ce = cross_entropy(predictions, target_labels)
                        loss_mask_norm = torch.norm(m_gen.get_raw_mask(), use_norm)
                        loss_mask_total = loss_mask_ce
                        if loss_mask_norm>mask_norm_bound:
                            loss_mask_total = loss_mask_total + loss_mask_norm

                        loss_mask_total.backward()
                        optimizerR_mask.step()
                
                loss_ce_list.append(loss_ce.detach().cpu())
                loss_dist_list.append(dist_loss.detach().cpu())
                loss_list.append(total_loss.detach().cpu())
                true_pred += torch.sum(torch.argmax(predictions, dim=1) == target_labels).detach().cpu()
                if not warm_up:
                    p_loss_list.append(p_loss.detach().cpu())
                    loss_mask_norm_list.append(loss_mask_norm.detach().cpu())
                    loss_std_list.append(loss_std.detach().cpu())
            
            loss_ce_list = torch.stack(loss_ce_list)
            loss_dist_list = torch.stack(loss_dist_list)
            loss_list = torch.stack(loss_list)
            acc_list = torch.stack(acc_list).detach().cpu()
            if not warm_up:
                p_loss_list = torch.stack(p_loss_list)
                loss_mask_norm_list = torch.stack(loss_mask_norm_list)
                loss_std_list = torch.stack(loss_std_list)
                avg_p_loss = torch.mean(p_loss_list)
                avg_loss_mask_norm = torch.mean(loss_mask_norm_list)
                avg_loss_std = torch.mean(loss_std_list)
                # print("avg_ce_loss:",avg_loss_ce)
                # print("avg_asr:",avg_acc)
                # print("avg_p_loss:",avg_p_loss)
                # print("avg_loss_mask_norm:",avg_loss_mask_norm)
                # print("avg_loss_std:",avg_loss_std)
                # if avg_acc.item()<atk_succ_threshold:
                #     print("@avg_asr lower than bound")
                # if avg_p_loss>1.0*p_loss_bound:
                #     print("@avg_p_loss larger than bound")
                # if avg_loss_mask_norm>1.0*mask_norm_bound:
                #     print("@avg_loss_mask_norm larger than bound")
                # if avg_loss_std>1.0*loss_std_bound:
                #     print("@avg_loss_std larger than bound")

            # avg_loss_ce = torch.mean(loss_ce_list)
            avg_loss_dist = torch.mean(loss_dist_list)
            # avg_loss = torch.mean(loss_list)
            avg_acc = torch.mean(acc_list)
            if not warm_up:
                mixed_value = avg_loss_dist.detach() - avg_acc + max(avg_p_loss.detach()-p_loss_bound,0)/p_loss_bound + max(avg_loss_mask_norm.detach()-mask_norm_bound,0)/mask_norm_bound + max(avg_loss_std.detach()-loss_std_bound,0)/loss_std_bound
                # print("mixed_value:", mixed_value)
                if mixed_value < self.mixed_value_best:
                    self.mixed_value_best = mixed_value
                self.weight_p = max(avg_p_loss.detach()-p_loss_bound,0)/p_loss_bound
                self.weight_acc = max(atk_succ_threshold-avg_acc,0)/atk_succ_threshold
                self.weight_std = max(avg_loss_std.detach()-loss_std_bound,0)/loss_std_bound
                
        m_gen.eval()
        self.latent_classifier.eval()
        unet.eval()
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
                features = (1-flip_mask)*features #- flip_mask*features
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
    
    
    def fix_neuron_flip(
        self, 
        m_gen: MaskGenerator, unet: UNet, target: int,
        trainloader, testloader, testloader_asr
    ):
        
        # ==================
        # Loading variables
        # ==================
        device = self.device
        
        # indices_ = np.where(np.array(self.torch_model.data.test.targets)!=target)[0]
        # test_data = Client_SubDataset(self.torch_model.data.test, indices=indices_)
        # this_cln_trainloader = torch.utils.data.DataLoader(test_data, batch_size=self.batch_size, shuffle=False)
        
        trainloader = torch.utils.data.DataLoader(self.torch_model.data.train, batch_size=self.batch_size)
        testloader = torch.utils.data.DataLoader(self.torch_model.data.test, batch_size=self.batch_size)
        # -----------------
        
        m_gen.eval()
        unet.eval()
        self.latent_classifier.eval()
        
        # ==========================
        # STRANGE: We should not assume the attack type
        # =========================
        # if opt.asr_test_type == "wanet":
        #     ckpt_path = opt.hand_set_model_path
        #     state_dict = torch.load(ckpt_path)
        #     identity_grid = state_dict["identity_grid"]
        #     noise_grid = state_dict["noise_grid"]
        #     grid_temps = (identity_grid + 0.5 * noise_grid / opt.input_height) * 1
        #     grid_temps = torch.clamp(grid_temps, -1, 1)
        #     opt.grid_temps = grid_temps
        # ---------------------------
        # test_ori(opt, trained_regression_model, testloader, flip=False)
        # test_ori_attack(opt, trained_regression_model, testloader_asr, flip=False)
        
        cross_entropy = nn.CrossEntropyLoss()
        for batch_idx, (inputs, labels) in enumerate(trainloader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            features_reversed = self.from_input_to_features(unet(inputs))
            out = self.from_features_to_output(features_reversed)
            loss_ce_transformed = cross_entropy(out, labels)
            
            features_ori = self.from_input_to_features(inputs)
            out = self.from_features_to_output(features_ori)
            loss_ce_ori = cross_entropy(out, labels)
            feature_dist = torch.nn.MSELoss(reduction='none').cuda()(features_ori, features_reversed).mean(0)
            
            flip_mask = m_gen.get_raw_mask()
            self.flip_mask = flip_mask
        
        return