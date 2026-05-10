import os
import warnings
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import cv2

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings('ignore')

# GPU configuration with memory limit
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Limit GPU memory to 3.5 GB (3500 MB)
        tf.config.experimental.set_virtual_device_configuration(
            gpus[0],
            [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=3500)]
        )
    except RuntimeError as e:
        print(e)

# Enable mixed precision for speed and memory efficiency
tf.keras.mixed_precision.set_global_policy('float16')
keras.config.enable_unsafe_deserialization()

# LOSS FUNCTIONS
@keras.utils.register_keras_serializable()
def charbonnier_loss(y_true, y_pred, eps=1e-3):
    return tf.reduce_mean(tf.sqrt(tf.square(y_true - y_pred) + eps**2))

@keras.utils.register_keras_serializable()
def ssim_loss(y_true, y_pred):
    return 1.0 - tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))

@keras.utils.register_keras_serializable()
def gradient_loss(y_true, y_pred):
    dy_true, dx_true = tf.image.image_gradients(y_true)
    dy_pred, dx_pred = tf.image.image_gradients(y_pred)
    return tf.reduce_mean(tf.abs(dx_true - dx_pred) + tf.abs(dy_true - dy_pred))

@keras.utils.register_keras_serializable()
def sobel_edge_loss(y_true, y_pred):
    y_true_gray = tf.image.rgb_to_grayscale(y_true)
    y_pred_gray = tf.image.rgb_to_grayscale(y_pred)
    true_edges = tf.image.sobel_edges(y_true_gray)
    pred_edges = tf.image.sobel_edges(y_pred_gray)
    true_mag = tf.sqrt(tf.square(true_edges[..., 0]) + tf.square(true_edges[..., 1]) + 1e-6)
    pred_mag = tf.sqrt(tf.square(pred_edges[..., 0]) + tf.square(pred_edges[..., 1]) + 1e-6)
    return tf.reduce_mean(tf.abs(true_mag - pred_mag))

@keras.utils.register_keras_serializable()
def color_consistency_loss(y_pred):
    r, g, b = tf.split(y_pred, 3, axis=-1)
    mean_r = tf.reduce_mean(r, axis=[1, 2])
    mean_g = tf.reduce_mean(g, axis=[1, 2])
    mean_b = tf.reduce_mean(b, axis=[1, 2])
    return tf.reduce_mean(tf.abs(mean_r - mean_g) + tf.abs(mean_g - mean_b) + tf.abs(mean_b - mean_r))

@keras.utils.register_keras_serializable()
def saturation_loss(y_pred, target_saturation=0.6):
    hsv = tf.image.rgb_to_hsv(y_pred)
    return tf.reduce_mean(tf.abs(hsv[..., 1] - target_saturation))

_vgg_model = None
def _initialize_vgg():
    global _vgg_model
    if _vgg_model is None:
        vgg = tf.keras.applications.VGG19(include_top=False, weights='imagenet', input_shape=(256,256,3))
        vgg.trainable = False
        layer_names = ['block1_conv2', 'block2_conv2', 'block3_conv4']
        outputs = [vgg.get_layer(name).output for name in layer_names]
        _vgg_model = tf.keras.Model(vgg.input, outputs)
        _vgg_model.trainable = False
    return _vgg_model

@keras.utils.register_keras_serializable()
def perceptual_loss(y_true, y_pred):
    perceptual_model = _initialize_vgg()
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_down = tf.image.resize(y_true, (256,256))
    y_pred_down = tf.image.resize(y_pred, (256,256))
    y_true_vgg = tf.keras.applications.vgg19.preprocess_input(y_true_down * 255.0)
    y_pred_vgg = tf.keras.applications.vgg19.preprocess_input(y_pred_down * 255.0)
    true_feats = perceptual_model(y_true_vgg)
    pred_feats = perceptual_model(y_pred_vgg)
    loss = 0.0
    for tf_feat, pf_feat in zip(true_feats, pred_feats):
        loss += tf.reduce_mean(tf.abs(tf.stop_gradient(tf_feat) - pf_feat))
    return loss / len(true_feats)

@keras.utils.register_keras_serializable()
def sr_combined_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    l1 = tf.reduce_mean(tf.abs(y_true - y_pred))
    char = charbonnier_loss(y_true, y_pred)
    ssim_l = ssim_loss(y_true, y_pred)
    grad_l = gradient_loss(y_true, y_pred)
    edge_l = sobel_edge_loss(y_true, y_pred)
    perc_l = perceptual_loss(y_true, y_pred)
    color_l = color_consistency_loss(y_pred)
    sat_l = saturation_loss(y_pred)
    return 1.0*l1 + 0.5*char + 0.3*ssim_l + 0.2*grad_l + 0.1*edge_l + 0.1*perc_l + 0.05*color_l + 0.05*sat_l

@keras.utils.register_keras_serializable()
def psnr_metric(y_true, y_pred):
    return tf.image.psnr(y_true, y_pred, max_val=1.0)

@keras.utils.register_keras_serializable()
def ssim_metric(y_true, y_pred):
    return tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))

@keras.utils.register_keras_serializable()
def spatial_attention_func(x):
    avg_pool = tf.reduce_mean(x, axis=-1, keepdims=True)
    max_pool = tf.reduce_max(x, axis=-1, keepdims=True)
    return tf.concat([avg_pool, max_pool], axis=-1)

@keras.utils.register_keras_serializable()
def color_constancy_loss(y_pred):
    r, g, b = tf.split(y_pred, 3, axis=-1)
    mean_r = tf.reduce_mean(r, axis=[1,2])
    mean_g = tf.reduce_mean(g, axis=[1,2])
    mean_b = tf.reduce_mean(b, axis=[1,2])
    return tf.reduce_mean(tf.abs(mean_r - mean_g) + tf.abs(mean_g - mean_b) + tf.abs(mean_b - mean_r))

@keras.utils.register_keras_serializable()
def total_variation_loss(y_pred):
    dx = y_pred[:, 1:, :, :] - y_pred[:, :-1, :, :]
    dy = y_pred[:, :, 1:, :] - y_pred[:, :, :-1, :]
    return tf.reduce_mean(tf.abs(dx)) + tf.reduce_mean(tf.abs(dy))

@keras.utils.register_keras_serializable()
def composite_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    l1 = tf.reduce_mean(tf.abs(y_true - y_pred))
    ssim_val = 1.0 - tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))
    p_loss = perceptual_loss(y_true, y_pred)
    true_grad_x = y_true[:, 1:, :, :] - y_true[:, :-1, :, :]
    true_grad_y = y_true[:, :, 1:, :] - y_true[:, :, :-1, :]
    pred_grad_x = y_pred[:, 1:, :, :] - y_pred[:, :-1, :, :]
    pred_grad_y = y_pred[:, :, 1:, :] - y_pred[:, :, :-1, :]
    t_loss = tf.reduce_mean(tf.abs(true_grad_x - pred_grad_x)) + tf.reduce_mean(tf.abs(true_grad_y - pred_grad_y))
    c_loss = color_constancy_loss(y_pred)
    e_loss = tf.reduce_mean(tf.square(tf.reduce_mean(y_pred, axis=[1,2,3]) - 0.5))
    tv_loss = total_variation_loss(y_pred)
    return 1.0*l1 + 0.5*ssim_val + 0.1*p_loss + 0.2*t_loss + 0.05*c_loss + 0.05*e_loss + 0.0001*tv_loss

@keras.utils.register_keras_serializable()
class ScaleLayer(layers.Layer):
    def __init__(self, scale=0.2, **kwargs):
        super().__init__(**kwargs)
        self.scale = scale
    def call(self, inputs):
        return inputs * self.scale
    def get_config(self):
        config = super().get_config()
        config.update({'scale': self.scale})
        return config

@keras.utils.register_keras_serializable()
class DepthToSpaceLayer(layers.Layer):
    def __init__(self, block_size=2, **kwargs):
        super().__init__(**kwargs)
        self.block_size = block_size
    def call(self, inputs):
        return tf.nn.depth_to_space(inputs, self.block_size)
    def get_config(self):
        config = super().get_config()
        config.update({'block_size': self.block_size})
        return config

# PREPROCESSING FUNCTIONS
def load_image(path, target_size=None):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if target_size:
        img = cv2.resize(img, target_size, interpolation=cv2.INTER_LANCZOS4)
    return img

def pad_to_multiple(img, multiple=32):
    h, w = img.shape[:2]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h or pad_w:
        img = np.pad(img, ((0,pad_h),(0,pad_w),(0,0)), mode='reflect')
    return img, (h,w), (pad_h,pad_w)

def unpad(img, orig_shape, padding):
    h,w = orig_shape
    ph, pw = padding
    return img[:h, :w]

def gaussian_window(size, sigma=None):
    if sigma is None:
        sigma = size / 6.0
    ax = np.arange(size) - size//2
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2. * sigma**2))
    return kernel.astype(np.float32)

def extract_patches(h, w, patch_size, overlap):
    stride = patch_size - overlap
    ys = list(range(0, h - patch_size + 1, stride))
    xs = list(range(0, w - patch_size + 1, stride))
    if not ys: ys = [0]
    if not xs: xs = [0]
    if ys[-1] + patch_size < h:
        ys.append(h - patch_size)
    if xs[-1] + patch_size < w:
        xs.append(w - patch_size)
    coords = [(y, x, y+patch_size, x+patch_size) for y in ys for x in xs]
    return coords

def process_patches(image, model, patch_size, overlap, window_func, batch_size=4, use_tta=False):
    h, w = image.shape[:2]
    acc = np.zeros_like(image, dtype=np.float32)
    weight = np.zeros((h,w), dtype=np.float32)
    window = window_func(patch_size)
    
    coords = extract_patches(h, w, patch_size, overlap)
    num_patches = len(coords)
    
    for i in range(0, num_patches, batch_size):
        batch_coords = coords[i:i+batch_size]
        batch_patches = []
        batch_windows = []
        batch_dims = []
        
        for y1, x1, y2, x2 in batch_coords:
            patch = image[y1:y2, x1:x2]
            if patch.shape[:2] != (patch_size, patch_size):
                patch = cv2.resize(patch, (patch_size, patch_size), interpolation=cv2.INTER_LINEAR)
            batch_patches.append(patch)
            batch_windows.append(window)
            batch_dims.append((y2-y1, x2-x1))
        
        batch_input = np.stack(batch_patches, axis=0).astype(np.float32)
        
        if use_tta:
            preds = model(batch_input)  # model is already tf.function without training arg
            flipped_input = np.flip(batch_input, axis=2)
            preds_flipped = model(flipped_input)
            preds_flipped = np.flip(preds_flipped, axis=2)
            preds = (preds + preds_flipped) / 2.0
        else:
            preds = model(batch_input)
        
        for idx, ((y1, x1, y2, x2), pred, win, (patch_h, patch_w)) in enumerate(zip(batch_coords, preds, batch_windows, batch_dims)):
            if pred.shape[:2] != (patch_h, patch_w):
                pred = cv2.resize(pred, (patch_w, patch_h), interpolation=cv2.INTER_LINEAR)
                win = cv2.resize(win, (patch_w, patch_h), interpolation=cv2.INTER_LINEAR)
            acc[y1:y2, x1:x2] += pred * win[..., np.newaxis]
            weight[y1:y2, x1:x2] += win
    
    weight = np.maximum(weight, 1e-8)
    return acc / weight[..., np.newaxis]

# POSTPROCESSING FUNCTIONS
def adaptive_detail_recovery(sr_img, original, strength_high=0.25, strength_low=0.05):
    h,w = sr_img.shape[:2]
    orig_up = cv2.resize(original, (w,h), interpolation=cv2.INTER_LANCZOS4)
    
    sr_yuv = cv2.cvtColor((sr_img*255).astype(np.uint8), cv2.COLOR_RGB2YCrCb).astype(np.float32)/255.0
    orig_yuv = cv2.cvtColor((orig_up*255).astype(np.uint8), cv2.COLOR_RGB2YCrCb).astype(np.float32)/255.0
    sr_y, orig_y = sr_yuv[...,0], orig_yuv[...,0]
    
    blur = cv2.GaussianBlur(orig_y, (0,0), 1.2)
    detail = orig_y - blur
    
    local_mean = cv2.GaussianBlur(orig_y, (5,5), 1.0)
    local_mean_sq = cv2.GaussianBlur(orig_y**2, (5,5), 1.0)
    local_var = np.maximum(local_mean_sq - local_mean**2, 0)
    
    strength = strength_low + (strength_high - strength_low) * np.clip(local_var / 0.01, 0, 1)
    dark = np.clip(1.0 - orig_y / 0.3, 0, 1)
    strength *= (1 - 0.5 * dark)
    
    enhanced_y = sr_y + detail * strength
    enhanced_y = np.clip(enhanced_y, 0, 1)
    
    sr_yuv[...,0] = enhanced_y
    enhanced_rgb = cv2.cvtColor((sr_yuv*255).astype(np.uint8), cv2.COLOR_YCrCb2RGB).astype(np.float32)/255.0
    return np.clip(enhanced_rgb, 0, 1)

def smart_grid_removal(img, kernel_size=5):
    gray = cv2.cvtColor((img*255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)/255.0
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2).astype(np.float32)
    
    mask = (grad_mag < 0.02).astype(np.float32)
    if kernel_size % 2 == 0:
        kernel_size += 1
    result = img.copy()
    for c in range(3):
        blurred = cv2.GaussianBlur(img[...,c], (kernel_size,kernel_size), sigmaX=0.8)
        result[...,c] = img[...,c] * (1 - mask) + blurred * mask
    return np.clip(result, 0, 1)

def mild_sharpen(img, strength=0.3):
    kernel = np.array([[0, -strength, 0],
                       [-strength, 1+4*strength, -strength],
                       [0, -strength, 0]])
    return cv2.filter2D(img, -1, kernel)

# CUSTOM OBJECTS LOADING
UNET_CUSTOM_OBJECTS = {
    'spatial_attention_func': spatial_attention_func,
    'color_constancy_loss': color_constancy_loss,
    'total_variation_loss': total_variation_loss,
    'perceptual_loss': perceptual_loss,
    'composite_loss': composite_loss,
    'psnr_metric': psnr_metric,
    'ssim_metric': ssim_metric,
    'charbonnier_loss': charbonnier_loss,
    'ssim_loss': ssim_loss,
    'gradient_loss': gradient_loss,
    'sobel_edge_loss': sobel_edge_loss,
    'color_consistency_loss': color_consistency_loss,
    'saturation_loss': saturation_loss,
    'sr_combined_loss': sr_combined_loss
}

SR_CUSTOM_OBJECTS = {
    'ScaleLayer': ScaleLayer,
    'DepthToSpaceLayer': DepthToSpaceLayer,
    'charbonnier_loss': charbonnier_loss,
    'ssim_loss': ssim_loss,
    'gradient_loss': gradient_loss,
    'sobel_edge_loss': sobel_edge_loss,
    'perceptual_loss': perceptual_loss,
    'color_consistency_loss': color_consistency_loss,
    'saturation_loss': saturation_loss,
    'sr_combined_loss': sr_combined_loss,
    'psnr_metric': psnr_metric,
    'ssim_metric': ssim_metric
}

def load_unet_model(path):
    return keras.models.load_model(path, custom_objects=UNET_CUSTOM_OBJECTS, compile=False)

def load_sr_model(path):
    return keras.models.load_model(path, custom_objects=SR_CUSTOM_OBJECTS, compile=False)

# ENHANCEMENT CLASS
class ImageEnhancer:
    
    def __init__(self, unet_model_path, sr_model_path):
        self.unet_model = load_unet_model(unet_model_path)
        self.sr_model = load_sr_model(sr_model_path)
        
        # Create tf.function wrappers that set training=False internally
        @tf.function
        def unet_infer(x):
            return self.unet_model(x, training=False)
        
        @tf.function
        def sr_infer(x):
            return self.sr_model(x, training=False)
        
        self.unet_infer = unet_infer
        self.sr_infer = sr_infer

    def enhance(self, input_path, output_path=None, use_tta=True):
        img = load_image(input_path)
        h_orig, w_orig = img.shape[:2]
        
        img_pad, orig_shape, padding = pad_to_multiple(img, 32)
        
        enhanced = process_patches(
            img_pad, self.unet_infer,
            patch_size=256,
            overlap=64,
            window_func=lambda s: gaussian_window(s, sigma=s/6),
            use_tta=use_tta
        )
        enhanced = unpad(enhanced, orig_shape, padding)
        enhanced = np.clip(enhanced, 0, 1)
        
        sr_input = enhanced
        h_sr, w_sr = sr_input.shape[:2]
        sr_output = np.zeros((h_sr*2, w_sr*2, 3), dtype=np.float32)
        weight_sr = np.zeros((h_sr*2, w_sr*2), dtype=np.float32)
        
        patch_in = 256
        patch_out = 512
        overlap_sr = 96
        coords_sr = extract_patches(h_sr, w_sr, patch_in, overlap_sr)
        
        win_in = gaussian_window(patch_in, sigma=patch_in/6)
        win_out = cv2.resize(win_in, (patch_out, patch_out), interpolation=cv2.INTER_LINEAR)
        
        for i in range(0, len(coords_sr), 4):
            batch_coords = coords_sr[i:i+4]
            batch_patches = []
            batch_dims = []
            batch_outs = []
            
            for y1,x1,y2,x2 in batch_coords:
                patch = sr_input[y1:y2, x1:x2]
                if patch.shape[:2] != (patch_in, patch_in):
                    patch = cv2.resize(patch, (patch_in, patch_in), interpolation=cv2.INTER_LINEAR)
                batch_patches.append(patch)
                batch_dims.append((y2-y1, x2-x1))
                batch_outs.append((y1*2, x1*2))
            
            batch_input = np.stack(batch_patches, axis=0).astype(np.float32)
            sr_patches = self.sr_infer(batch_input)
            
            for idx, (sr_patch, (patch_h, patch_w), (out_y, out_x)) in enumerate(zip(sr_patches, batch_dims, batch_outs)):
                out_h, out_w = patch_h*2, patch_w*2
                sr_patch_crop = sr_patch[:out_h, :out_w]
                win_crop = win_out[:out_h, :out_w]
                sr_output[out_y:out_y+out_h, out_x:out_x+out_w] += sr_patch_crop * win_crop[..., np.newaxis]
                weight_sr[out_y:out_y+out_h, out_x:out_x+out_w] += win_crop
        
        weight_sr = np.maximum(weight_sr, 1e-8)
        final = sr_output / weight_sr[..., np.newaxis]
        final = np.clip(final, 0, 1)
        
        if final.shape[:2] != (h_orig*2, w_orig*2):
            final = cv2.resize(final, (w_orig*2, h_orig*2), interpolation=cv2.INTER_LANCZOS4)
        
        final = adaptive_detail_recovery(final, img)
        final = smart_grid_removal(final, kernel_size=7)
        final = mild_sharpen(final, strength=0.2)
        final = np.clip(final, 0, 1)
        
        orig_bgr = cv2.cvtColor((img*255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        enh_bgr = cv2.cvtColor((enhanced*255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        final_bgr = cv2.cvtColor((final*255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cv2.imwrite(output_path, final_bgr)
        
        return {
            'original': orig_bgr,
            'enhanced': enh_bgr,
            'final': final_bgr,
            'original_shape': (h_orig, w_orig),
            'final_shape': final.shape[:2]
        }