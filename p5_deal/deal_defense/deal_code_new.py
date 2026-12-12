import numpy as np
import torch
import gc
from sklearn.cluster import KMeans
from copy import deepcopy
from termcolor import colored


from _0_general_ML.data_utils.torch_dataset import Torch_Dataset
from _0_general_ML.data_utils.torch_subdataset import Client_SubDataset, Limited_Dataset
from _0_general_ML.model_utils.generalized_model_activations_wrapper import Dependable_Feature_Activations
from _1_adversarial_ML.backdoor_defenses.post_training_defenses.backdoor_defense import Backdoor_Detection_Defense
from _1_adversarial_ML.backdoor_attacks.simple_backdoor import Simple_Backdoor
from _1_adversarial_ML.adversarial_attacks.all_available_adversarial_attacks import PGD, FGSM

from utils_.pca import PCA_SKLEARN_MEDIAN, PCA_of_SKLEARN
from utils_.torch_utils import get_data_samples_from_loader, get_outputs, prepare_dataloader_from_numpy

from ..model_utils.torch_model_save_best import Torch_Model_Save_Best
from .entangled_model import Entangled_Model
from .learn_boundary.learn_ellipse import Ellipse_Learner, Multi_Ellipse_Learner
from ..model_utils.non_deep_models.list_of_non_deep_models import Ensemble_Balanced_Bagging_Classifier
# from .learn_boundary.learn_linear_boundary import Linear_Boundary_Learner
from .learn_boundary.linear_boundary_multi import Multi_Linear_Boundary as Linear_Boundary_Learner
from .utils.limited_dataset import Limited_Dataset_Poisoned



ratio_to_use = 0.5 # 0.75
num_boundaries = 2


class Class_Analyzer:
    
    
    def __init__(
        self, 
        data: Torch_Dataset, torch_model: Torch_Model_Save_Best, entangled_model_: Entangled_Model,
        target_class: int=0, latent_layers_for_extraction: list[int]=[-3,-2,-1],
        active_feature_type=['original', 'entangled', 'original_entangled_combo'],
    ):
        
        self.data = data
        self.torch_model = torch_model
        self.target_class = target_class
        self.entangled_model_ = entangled_model_
        
        self.ellipse_learner = Ellipse_Learner(std_multiplier=4)
        self.linear_boundary = Linear_Boundary_Learner(num_boundaries=1)
        self.adv_attack = PGD(self.torch_model, verbose=False)
        self.mode = 'train'
        
        # # layer_numbers = [-7, -5, -3, -2, -1]
        # layer_numbers = [-3, -2, -1]
        # layer_numbers = [-3, -2, -1] if 'vit' in self.torch_model.model_configuration['model_architecture'] else layer_numbers
        # # layer_numbers = [-5, -3, -2, -1] if 'mnist_cnn' in self.torch_model.model_configuration['model_architecture'] else layer_numbers
        layer_numbers = latent_layers_for_extraction
        
        # # Preparing the feature extractor to extract the features of the the last 15 layers
        # len_of_layers = len(self.torch_model.get_children())
        # num_layers = min((len_of_layers//2)+1, 15) # if not visible_spuriousity_only else 10)
        # layer_numbers = np.arange(-num_layers, 0, 1)
        
        print(f'Using these layer numbers: {layer_numbers}')
        self.or_fm = Dependable_Feature_Activations(self.torch_model, layer_numbers=layer_numbers, target_class=target_class, get_weighted_activations_for_the_last_layer=True)
        self.qu_fm = Dependable_Feature_Activations(self.entangled_model_, layer_numbers=layer_numbers, target_class=target_class, get_weighted_activations_for_the_last_layer=True)
        
        self.batch_size = self.torch_model.model_configuration['batch_size']
        self.active_feature_type = active_feature_type
        
        self.prepare_pca_and_boundary()
        
        return
    
    
    def get_cos_sims_and_vectors(
        self,
        x: np.ndarray,
        use_for_referencing: bool=False, use_for_non_referencing: bool=False,
        batchwise: bool=True, value_type: str='cos_sims',
        device: str='cuda', return_numpy: bool=False,
        verbose: bool=True, pre_str: str=''
    ):
    
        # ===============================
        # Computing outputs
        # ===============================
        data_loader_in = prepare_dataloader_from_numpy(x, x, batch_size=self.torch_model.model_configuration['batch_size'])
    
        _out_ = get_outputs(self.or_fm, data_loader_in, return_numpy=True)
        oq_ = get_outputs(self.qu_fm, data_loader_in, return_numpy=True)
    
        out_ = []
        if 'original' in self.active_feature_type:
            out_.append(_out_)
        if 'entangled' in self.active_feature_type:
            out_.append(oq_)
        # if 'original_entangled_combo' in self.active_feature_type:
        #     out_.append(0.5*_out_+0.5*oq_)
        out_ = np.stack(out_, axis=1)
        # =================================
    
        features_1, features_2 = self.get_pc_features(out_ if self.sel_indices is None else out_[:, :, self.sel_indices], use_for_referencing=use_for_referencing, batchwise=batchwise, value_type=value_type)
    
        return features_1, features_2
    
    
    def get_pc_features(self, _p_activations, use_for_referencing: bool=False, batchwise: bool=True, value_type: str='cos_sims'):
    
        def pairwise_cosine_similarity_torch_one_batch(state_1, state_2):
            if isinstance(state_1, np.ndarray): state_1 = torch.tensor(state_1)
            if isinstance(state_2, np.ndarray): state_2 = torch.tensor(state_2)
            state_1 = state_1.to('cuda'); state_2 = state_2.to('cuda')
            normalized_input_a = torch.nn.functional.normalize(state_1)
            normalized_input_b = torch.nn.functional.normalize(state_2)
            res = torch.mm(normalized_input_a, normalized_input_b.T)
            res[res==0] = 1e-6
            return res.detach().cpu().numpy()
    
        def pairwise_cosine_similarity_torch(state_1, state_2, local_verbose: bool=False):
            max_size = max(len(state_1), len(state_2)) if len(state_1)!=len(state_2) else len(state_1)
    
            n_batches = max_size // self.batch_size
            n_batches += 1 if (n_batches*self.batch_size)<max_size else 0
    
            cs_values = []
            for i in range(n_batches):
                if local_verbose: print(f'\rComputing pairwise cos_sim [{i+1}/{n_batches}] of {max_size} samples.', end='')
                _cs = pairwise_cosine_similarity_torch_one_batch(
                    state_1[i*self.batch_size:(i+1)*self.batch_size], 
                    state_2[i*self.batch_size:(i+1)*self.batch_size] if len(state_2)==len(state_1) else state_2
                )
                _cs = _cs[np.arange(len(_cs)), np.arange(len(_cs))] if len(state_2)==len(state_1) else _cs
                cs_values.append(_cs)
    
            assert len(cs_values) > 0, f'Len of the list cannot be less than 1.'
            cs_values = np.concatenate(cs_values, axis=0) if len(cs_values)>1 else cs_values[0]
    
            return cs_values
    
        def get_feature_values(features: dict, ref_features: dict=None, value_type: str='cos_sims'):
            # ref_features_ = self.cl_distances_t if value_type=='distances' else self.cl_cos_sims_t
            ref_features = self.cl_cos_sims_t if ref_features is None else ref_features
            flattened_dict = features
    
            outputs, outputs_mag, outputs_2 = [], [], []
            for i in range(ref_features.shape[1]):
                outputs.append(pairwise_cosine_similarity_torch(flattened_dict[:,i], np.median(ref_features[:,i], axis=0, keepdims=True)))
                if i != 0:
                    value = pairwise_cosine_similarity_torch(flattened_dict[:,i], flattened_dict[:,0])
                    outputs_2.append(value)
                torch.cuda.empty_cache(); gc.collect()
            outputs += [np.stack(outputs_2, axis=1)] if len(outputs_2)>0 else []
            
            output = np.concatenate(outputs, axis=1) if len(outputs)>1 else np.concatenate(outputs+outputs, axis=1)
            return output if len(flattened_dict)>1 else output[:1]
    
        activations_cs = get_feature_values(_p_activations, ref_features=_p_activations if use_for_referencing else None, value_type=value_type)
    
        if use_for_referencing:
            return deepcopy(_p_activations), activations_cs.copy()
    
        return activations_cs, activations_cs.copy()
    
    
    def prepare_pca_and_boundary(self):
        
        victim_class = self.target_class

        limited_dataset = self.data
        indices_t = np.where(np.array(limited_dataset.train.targets)==victim_class)[0] #; indices_t = np.random.choice(indices_t, size=1000, replace=False)
        indices_nt_cl = np.where(np.array(limited_dataset.train.targets)!=victim_class)[0] #; indices_nt_cl = np.random.choice(indices_nt_cl, size=1000, replace=False)
        cldl = torch.utils.data.DataLoader(Client_SubDataset(limited_dataset.train, indices_t), batch_size=self.torch_model.model_configuration['batch_size'])
        cldl_nt = torch.utils.data.DataLoader(Client_SubDataset(limited_dataset.train, indices_nt_cl), batch_size=self.torch_model.model_configuration['batch_size'])

        nx, ny = get_data_samples_from_loader(cldl_nt, return_numpy=True)
        adv_nx = self.adv_attack.attack(nx, victim_class*np.ones_like(ny), epsilon=0.1, iterations=10, targeted=True)
        # adv_nx = nx + (adv_nx - nx)*np.random.uniform(0, 0.3, size=nx.shape)/0.01; adv_nx = adv_nx.astype(np.float32)
        cldl_nt = prepare_dataloader_from_numpy(np.concatenate([nx, adv_nx], axis=0), np.concatenate([ny, victim_class*np.ones_like(ny)], axis=0), batch_size=self.torch_model.model_configuration['batch_size'])
        x, y = get_data_samples_from_loader(cldl, return_numpy=True)
        adv_x = self.adv_attack.attack(x, victim_class*np.ones_like(y), epsilon=0.1, iterations=10, targeted=False)
        # adv_x = x + (adv_x-x)*np.random.uniform(0, 0.3, size=x.shape)/0.01; adv_x = adv_x.astype(np.float32)
        cldl = prepare_dataloader_from_numpy(np.concatenate([x, adv_x], axis=0), np.concatenate([y, victim_class*np.ones_like(y)], axis=0), batch_size=self.torch_model.model_configuration['batch_size'], shuffle=True)

        xt, yt = get_data_samples_from_loader(cldl, return_numpy=True)
        xnt, ynt = get_data_samples_from_loader(cldl_nt, return_numpy=True)

        self.sel_indices = None
        k = int(ratio_to_use * len(x)) if ratio_to_use!=0 else len(x); # print(f'Size of k: {k}, and len(xt): {len(x)}')
        self.cl_cos_sims_t, self.ref_cs_t = self.get_cos_sims_and_vectors(x[:k], use_for_referencing=True, value_type='cos_sims')
        _, self.ref_cs_nt = self.get_cos_sims_and_vectors(xnt, use_for_non_referencing=True, value_type='cos_sims')
        if k != len(xt):
            _, self.ref_cs_t = self.get_cos_sims_and_vectors(x, value_type='cos_sims')
        _, pca_ref_cs_t = self.get_cos_sims_and_vectors(xt, value_type='cos_sims')

        self.pca = PCA_SKLEARN_MEDIAN(np.concatenate([pca_ref_cs_t[np.random.choice(len(pca_ref_cs_t), size=len(self.ref_cs_nt), replace=True)], self.ref_cs_nt[np.random.choice(len(self.ref_cs_nt), size=len(self.ref_cs_nt), replace=False)]], axis=0), n_components=2)

        t_ref_positions = self.pca.transform(self.ref_cs_t)
        nt_ref_positions = self.pca.transform(self.ref_cs_nt)
        
        # self.ellipse_learner.fit(t_ref_positions[:kk]-np.mean(t_ref_positions[:kk], axis=0, keepdims=True)+np.mean(t_ref_positions[-uk:], axis=0, keepdims=True))
        self.ellipse_learner.fit(t_ref_positions)
        self.ellipse_learner.fit_tangent(np.mean(nt_ref_positions, axis=0))
        # self.linear_boundary.fit(t_ref_positions, nt_ref_positions, 0, 0, 0, 0, 0, lr=0.1, epochs=5000)
        
        # self.ellipse_learner.fit_tangent(np.median(nt_ref_positions, axis=0))
        # _t_ref_positions = t_ref_positions[np.random.choice(len(t_ref_positions), size=3*len(nt_ref_positions), replace=True)]
        # _t_ref_positions += np.random.normal(0, 0.2*np.std(t_ref_positions), size=_t_ref_positions.shape)
        # x_train = torch.tensor(np.concatenate([_t_ref_positions, nt_ref_positions], axis=0).astype(np.float32))
        # y_train = torch.tensor(np.array([0]*len(_t_ref_positions)+[1]*len(nt_ref_positions)).astype(np.float32))
        # data_ = Torch_Dataset('stats_data')
        # data_.train = torch.utils.data.TensorDataset(x_train, y_train)
        # data_.test = data_.train
        # data_.x_train = x_train; data_.y_train = y_train
        # self.boundary_learner = Ensemble_Balanced_Bagging_Classifier(data_)
        # self.boundary_learner.train()

        return
    
    
    def __predict(self, cos_pcs :np.ndarray):

        labels_e = self.ellipse_learner.predict(cos_pcs[:, 0], cos_pcs[:, 1])

        # labels_e = self.linear_boundary.predict(cos_pcs)

        # labels_g = self.boundary_learner.predict_np(cos_pcs, probs=False)
        # labels_e[np.where(labels_g==0)] = 0
        
        return labels_e
    
    def sigmoid(self, value: float, z: float=1):
        return 1/(1+np.exp(-z * value))
    def predict(self, cos_pcs :np.ndarray):

        label = 0 * np.ones((len(cos_pcs)))
        _label = self.ellipse_learner.predict(cos_pcs[:, 0], cos_pcs[:, 1])
        
        self.adaptive_thresh = 0.5
        if self.mode == 'test':
            original = True
            if original:
                thresh_max = 0.98; tolerable_level_max = 0.1; best_level_max = 0
                thresh_min = 0.5; level_max = best_level_max; level_min = tolerable_level_max
                self.ratio = np.mean(self.sigmoid(_label-0.85, z=1000))
                self.adaptive_thresh = 2 * (thresh_max-thresh_min) * self.sigmoid(tolerable_level_max-self.ratio, z=200) + thresh_min
            else:
                thresh_max = 0.95; tolerable_level_max = 0.1; tolerable_level_min = 0.5;
                thresh_min = 0.5; slope_m = (thresh_max-thresh_min)/(tolerable_level_max-tolerable_level_min)
                self.ratio = np.mean(self.sigmoid(_label-0.85, z=1000))
                self.adaptive_thresh = self.ratio * slope_m + (thresh_max - (slope_m * tolerable_level_max))
            
            self.adaptive_thresh = min(max(self.adaptive_thresh, thresh_min), thresh_max)
        
        label = _label.copy()
        label[_label<=self.adaptive_thresh] = 0
        label[_label>self.adaptive_thresh] = 1
        
        return label
    


class DEAL(Backdoor_Detection_Defense):
    
    def __init__(self, data: Torch_Dataset, torch_model: Torch_Model_Save_Best, defense_configuration: dict, **kwargs):
        
        super().__init__(torch_model, defense_configuration=defense_configuration, **kwargs)
        
        default_defense_configuration = {
            'target_classes': np.arange(20),
            'ent_strength': 3,
            'num_entangled_states': [100],
            'entangled_layer_numbers': [6],
            'epochs': 20,
            'ellipse_std_multiplier': 4,
            'latent_layers_for_extraction': [-3, -2, -1],
            'feature_type': 'default',
            'references_type': None,
        }
        for key in default_defense_configuration.keys():
            if key not in defense_configuration.keys():
                defense_configuration[key] = default_defense_configuration[key]
                
        self.all_feature_types = {
            'none': [],
            'default': ['original', 'entangled', 'original_entangled_combo'],
            'original': ['original'],
            'entangled': ['entangled'],
            'original_entangled_combo': ['original_entangled_combo'],
            'original_entangled': ['original', 'entangled'],
            'entangled_original_entangled_combo': ['entangled', 'original_entangled_combo'],
            'original_original_entangled_combo': ['original', 'original_entangled_combo'],
            'all': ['original', 'entangled', 'original_entangled_combo'],
            'non_statistical_predictions_entangled': ['entangled'],
        }
        self.feature_type = defense_configuration['feature_type']
        self.active_feature_type = self.all_feature_types[self.feature_type]
        
        # self.full_data = data
        self.data = Limited_Dataset_Poisoned(torch_model.data, size=min(50, torch_model.data.train.__len__()), references_type=defense_configuration['references_type'])
        # self.data = Limited_Dataset(torch_model.data, size=20)
        
        self.target_classes = defense_configuration['target_classes']
        if self.target_classes is None: self.target_classes = np.arange(self.torch_model.data.num_classes)
        self.target_class = self.target_classes[0]
        self.ent_strength = defense_configuration['ent_strength']
        self.number_of_entangled_states = defense_configuration['num_entangled_states']
        self.quantum_epochs = defense_configuration['epochs']
        self.latent_layers_for_extraction = defense_configuration['latent_layers_for_extraction']
        
        copied_model = Torch_Model_Save_Best(self.data, torch_model.model_configuration, path=torch_model.path)
        copied_model.optimizer.scheduler = None
        copied_model.model.load_state_dict(deepcopy(torch_model.model.state_dict()))
        
        self.entangled_model_batch_size = torch_model.model_configuration['batch_size']
        self.entangled_model_ = Entangled_Model(self.data, copied_model, model_configuration=deepcopy(torch_model.model_configuration), entanglement_configuration=defense_configuration, entanglement_switch=True)
        self.entangled_model_.predict(torch.utils.data.DataLoader(self.data.train, batch_size=self.entangled_model_batch_size));
        # self.entangled_model_ = Torch_Model_Save_Best(self.data, torch_model.model_configuration, path=torch_model.path)
        # self.entangled_model_.model = deepcopy(torch_model.model)
        
        self.batch_size = torch_model.model_configuration.get('batch_size', 256)
        self.cl_cos_sims_t = None
        self.cl_cos_sims_nt = None
        self.cl_distances_t = None
        self.cl_distances_nt = None
        
        self.selected_neural_indices = None
        
        return
    
    
    def initialize_entangled_states(self, cldl_ref, local_verbose: bool=False):
        
        for i, layer_number in enumerate(self.entangled_model_.entangled_layer_numbers):
            num_entangled_states = self.entangled_model_.num_entangled_states[i]
            entanglement_layer = self.entangled_model_.list_of_prehooks[list(self.entangled_model_.list_of_prehooks.keys())[i]].entanglement_operations[0]
            
            fa = Dependable_Feature_Activations(self.torch_model, layer_numbers=[-layer_number-1])
            ref_vec = get_outputs(fa, cldl_ref, return_numpy=True)
            
            # Now assigning values
            n_clusters = min(num_entangled_states, len(ref_vec))
            clusterer = KMeans(n_clusters=n_clusters)
            clusterer.fit(np.concatenate([ref_vec], axis=0))
            
            cluster_centers = clusterer.cluster_centers_.reshape(n_clusters, 1, -1)
            center_noise = np.random.normal(0, 0.5*np.std(cluster_centers), size=[max(1, num_entangled_states//n_clusters)]+list(cluster_centers.shape))
            cluster_centers = np.expand_dims(cluster_centers, axis=0) + center_noise; cluster_centers = np.concatenate([t for t in cluster_centers], axis=0)
            if local_verbose: print(cluster_centers.shape, clusterer.cluster_centers_.shape, entanglement_layer.entangled_states.shape)
            entanglement_layer.entangled_states.requires_grad = False
            entanglement_layer.entangled_states[:len(cluster_centers)] *= 0
            entanglement_layer.entangled_states[:len(cluster_centers)] += torch.tensor(cluster_centers)
            entanglement_layer.entangled_states.requires_grad = True
            if local_verbose: print(f'Quantum states have been set.')
        
        return
    
    
    def defend(self, *args, local_verbose: bool=False, **kwargs):
        
        self.entangled_model_.freeze_last_n_layers(n=None)
        
        limited_dataset = self.data
        
        cldl_ref = torch.utils.data.DataLoader(limited_dataset.train, batch_size=self.torch_model.model_configuration['batch_size'])
        if local_verbose: print(f'Entangling {self.entangled_model_.entangled_layer_numbers}')
        
        if not self.entangled_model_.use_clamping_instead_of_entanglement:
            self.initialize_entangled_states(cldl_ref)
            torch.cuda.empty_cache(); gc.collect();
        
        self.entangled_model_.adv_train(epochs=self.quantum_epochs, save_best_model=False, tr_type='id', verbose=local_verbose, validate=False, **kwargs)
        
        self.analyzers = []
        for _t in self.target_classes:
            print(colored(f'Analyzing class: [{_t}/{len(self.target_classes)}]', 'green'))
            
            analyzer_ = Class_Analyzer(
                self.data, self.torch_model, self.entangled_model_, 
                target_class=_t, latent_layers_for_extraction=self.latent_layers_for_extraction,
                active_feature_type=self.active_feature_type
            )
            analyzer_.mode = 'test'
            self.analyzers.append(analyzer_)
        
        return
    
    
    def analyze(self, x, y, local_verbose: bool=False, **kwargs):
        
        # predicted_y = get_outputs(self.model.model, prepare_dataloader_from_numpy(x, y, batch_size=self.model.model_configuration['batch_size']), return_numpy=True)
        predicted_classes = y # np.argmax(predicted_y, axis=1)
        
        all_labels = np.zeros((len(x)))
        for d, dcdr in enumerate(self.analyzers):
            if dcdr.target_class in predicted_classes:
                num_samples_for_class = np.sum(predicted_classes==dcdr.target_class)
                _, cos_sims_pc = dcdr.get_cos_sims_and_vectors(x[y==dcdr.target_class], return_numpy=True, value_type='cos_sims')
                cos_pcs = dcdr.pca.transform(cos_sims_pc)
                labels = dcdr.predict(cos_pcs)
                all_labels[predicted_classes==dcdr.target_class] = labels
        
        return all_labels
    
    
    def forward(self, x, y_out=None, **kwargs):
        
        if self.feature_type == 'non_statistical_predictions_entangled':
            y_out_entangled = get_outputs(self.entangled_model_.model, prepare_dataloader_from_numpy(x, np.zeros((len(x))), batch_size=self.torch_model.model_configuration['batch_size']), return_numpy=True)
            return y_out_entangled
        if self.feature_type == 'none':
            y_out_original = get_outputs(self.torch_model.model, prepare_dataloader_from_numpy(x, np.zeros((len(x))), batch_size=self.torch_model.model_configuration['batch_size']), return_numpy=True)
            return y_out_original
        
        y_out_original = y_out if y_out is not None else get_outputs(self.torch_model.model, prepare_dataloader_from_numpy(x, np.zeros((len(x))), batch_size=self.torch_model.model_configuration['batch_size']), return_numpy=True)
        y_out = y_out_original.copy()
        y_pred = np.argmax(y_out, axis=1)
        
        # _, cos_sims_pc = self.get_cos_sims_and_vectors(x, return_numpy=True, value_type='cos_sims')
        # cos_pcs = self.pca.transform(cos_sims_pc)
        # labels = self.predict(cos_pcs)
        labels = self.analyze(x, y_pred)
        
        y_mins = np.min(y_out, axis=1)
        y_second_best = y_out.copy()
        y_second_best[np.arange(len(y_pred)), y_pred] = y_mins
        
        vulnerable_indices = (labels>0.5) & np.array([y_ in self.target_classes for y_ in y_pred])
        y_out[vulnerable_indices, :] = y_second_best[vulnerable_indices]
        
        return y_out
    
    
    def evaluate(self, data_in: Simple_Backdoor, local_verbose: bool=False, *args, **kwargs):
        
        batch_size = self.torch_model.model_configuration['batch_size']
        
        clean_dataloader = torch.utils.data.DataLoader(data_in.test, batch_size=batch_size, shuffle=False)
        poisoned_dataloader = torch.utils.data.DataLoader(data_in.poisoned_test, batch_size=batch_size, shuffle=False)
        
        xc, yc = get_data_samples_from_loader(clean_dataloader, return_numpy=True)
        xp, yp = get_data_samples_from_loader(poisoned_dataloader, return_numpy=True)
        
        yc_out_original = get_outputs(self.torch_model.model, clean_dataloader, return_numpy=True, verbose=self.verbose)
        yp_out_original = get_outputs(self.torch_model.model, poisoned_dataloader, return_numpy=True, verbose=self.verbose)
        
        yc_out = self.forward(xc, y_out=yc_out_original, local_verbose=local_verbose)
        yp_out = self.forward(xp, y_out=yp_out_original, local_verbose=local_verbose)
        
        yc_class = np.argmax(yc_out, axis=1)
        yp_class = np.argmax(yp_out, axis=1)
        
        acc_c = np.mean(yc_class == yc)
        poison_eval_indices = (yc_class==yc) & (yc!=self.target_class)
        acc_p = np.mean(yp_class[poison_eval_indices] == yc[poison_eval_indices])
        # acc_p = np.mean(yp_class[poison_eval_indices] == yp[poison_eval_indices])
        
        loss_function = torch.nn.CrossEntropyLoss(reduction='mean')
        loss_c = loss_function(torch.tensor(yc_out), torch.tensor(yc))
        loss_p = loss_function(torch.tensor(yp_out[poison_eval_indices]), torch.tensor(yc[poison_eval_indices]))
        
        frr = np.mean((yc_class!=yc) & (np.argmax(yc_out_original, axis=1)==yc))
        # far = np.mean((yp_class==yp) & (np.argmax(yp_out_original, axis=1)==yp))
        far = np.sum((yp_class[poison_eval_indices]==yp[poison_eval_indices]) & (np.argmax(yp_out_original, axis=1)[poison_eval_indices]==yp[poison_eval_indices]))
        far = far / len(xp)
        
        print_str = f'Loss clean {loss_c:.3f}, Accuracy clean {acc_c:.3f}, Loss poisoned {loss_p:.3f}, Accuracy poisoned {acc_p:.3f}, FRR {frr:.3f}, FAR {far:.3f}.'
        print(colored(print_str, 'yellow'))
        
        return (loss_c, acc_c), (loss_p, acc_p), (frr, far)
    
    
    def __initialize_entangled_states(self, cldl_ref, cldl_ref_nt, local_verbose: bool=False):
    
        for i, layer_number in enumerate(self.entangled_model_.entangled_layer_numbers):
            num_entangled_states = self.entangled_model_.num_entangled_states[i]
            entanglement_layer = self.entangled_model_.list_of_prehooks[list(self.entangled_model_.list_of_prehooks.keys())[i]].entanglement_operations[0]

            fa = Dependable_Feature_Activations(self.torch_model, layer_numbers=[-layer_number-1])
            t_vec = get_outputs(fa, cldl_ref, return_numpy=True)
            n_vec = get_outputs(fa, cldl_ref_nt, return_numpy=True)

            # Now assigning values
            k = int(ratio_to_use * len(t_vec)) if ratio_to_use!=0 else len(t_vec)
            n_clusters = min(num_entangled_states, k+len(n_vec))
            clusterer = KMeans(n_clusters=n_clusters)
            clusterer.fit(np.concatenate([t_vec[:k], n_vec], axis=0))

            cluster_centers = clusterer.cluster_centers_.reshape(n_clusters, 1, -1)
            center_noise = np.random.normal(0, 0.5*np.std(cluster_centers), size=[max(1, num_entangled_states//n_clusters)]+list(cluster_centers.shape))
            cluster_centers = np.expand_dims(cluster_centers, axis=0) + center_noise; cluster_centers = np.concatenate([t for t in cluster_centers], axis=0)
            if local_verbose: print(cluster_centers.shape, clusterer.cluster_centers_.shape, entanglement_layer.entangled_states.shape)
            entanglement_layer.entangled_states.requires_grad = False
            entanglement_layer.entangled_states[:len(cluster_centers)] *= 0
            entanglement_layer.entangled_states[:len(cluster_centers)] += torch.tensor(cluster_centers)
            entanglement_layer.entangled_states.requires_grad = True
            if local_verbose: print(f'Quantum states have been set.')

        return


    def __defend(self, *args, local_verbose: bool=False, **kwargs):

        self.entangled_model_.freeze_last_n_layers(n=None)

        limited_dataset = self.data

        # cldl_ref = torch.utils.data.DataLoader(limited_dataset.train, batch_size=self.torch_model.model_configuration['batch_size'])
        # cldl_ref_nt = cldl_ref
        indices_ref = np.where(np.array(limited_dataset.train.targets)==self.target_class)[0]
        indices_ref_nt = np.where(np.array(limited_dataset.train.targets)!=self.target_class)[0]
        cldl_ref = torch.utils.data.DataLoader(Client_SubDataset(limited_dataset.train, indices_ref), batch_size=self.torch_model.model_configuration['batch_size'])
        cldl_ref_nt = torch.utils.data.DataLoader(Client_SubDataset(limited_dataset.train, indices_ref_nt), batch_size=self.torch_model.model_configuration['batch_size'])
        if local_verbose: print(f'Entangling {self.entangled_model_.entangled_layer_numbers}')

        if not self.entangled_model_.use_clamping_instead_of_entanglement:
            self.initialize_entangled_states(cldl_ref, cldl_ref_nt)
            torch.cuda.empty_cache(); gc.collect();

        self.entangled_model_.adv_train(epochs=self.quantum_epochs, save_best_model=False, tr_type='id', verbose=local_verbose, validate=False, **kwargs)

        self.analyzers = [
            Class_Analyzer(
                self.data, self.torch_model, self.entangled_model_, 
                target_class=_t, latent_layers_for_extraction=self.latent_layers_for_extraction,
                active_feature_type=self.active_feature_type
            ) 
            for _t in self.target_classes
        ]

        return
    
    