"""Export the two source priors and two task predictions, never an invented D0."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from common import save_image


def scalar_array(tensor):
    return tensor.detach().float().cpu()[0, 0].numpy()


def colorize(values, valid):
    gray = np.round(np.clip(values, 0, 1)*255).astype(np.uint8)
    rgb = cv2.cvtColor(cv2.applyColorMap(gray, cv2.COLORMAP_MAGMA), cv2.COLOR_BGR2RGB)
    rgb[~valid] = 0
    return Image.fromarray(rgb)


def save_depth_outputs(depth_vis, depth_ir, aux, output, name):
    """Save one sample. PNG colors are relative display values, not distances."""
    output, relative = Path(output), Path(name).with_suffix('.png')
    arrays, panels = {}, []
    for modality, source in [('vis', depth_vis), ('ir', depth_ir)]:
        valid = scalar_array(aux['valid_'+modality]).astype(bool)
        teacher = scalar_array(source)
        arrays['depth_'+modality] = teacher
        arrays['valid_'+modality] = valid
        key = 'depth_'+modality
        save_image(source, output/key/'gray'/relative)
        save_image(aux['valid_'+modality], output/key/'valid'/relative)
        teacher_color = colorize(teacher, valid)
        path = output/key/'color'/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        teacher_color.save(path)
        panels.append((modality.upper()+' teacher prior', teacher_color))
        key = 'depth_pred_'+modality
        if key in aux:
            prediction = scalar_array(aux[key])
            arrays[key] = prediction
            save_image(aux[key], output/key/'gray'/relative)
            # Predictions exist everywhere, including pixels without teacher support.
            color = colorize(prediction, np.ones_like(valid))
            path = output/key/'color'/relative
            path.parent.mkdir(parents=True, exist_ok=True)
            color.save(path)
            panels.append((modality.upper()+' task prediction', color))
        for stage, prediction in enumerate(aux.get('depth_predictions_'+modality, ())):
            arrays[f'depth_pred_{modality}_stage_{stage+1}'] = scalar_array(prediction)
        for kind in ('geometry_delta', 'depth_boundary'):
            key = kind+'_'+modality
            if key in aux:
                value = aux[key].detach().abs().mean(1, keepdim=True)
                arrays[key] = scalar_array(value)
                save_image(value/value.amax().clamp_min(1e-8), output/key/relative)
    numeric = output/'depth_numeric'/relative.with_suffix('.npz')
    numeric.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(numeric, **arrays)
    h, w = teacher.shape
    display_w = max(w, 180)
    display_h = round(h*display_w/w)
    panel = Image.new('RGB', (display_w*len(panels), display_h+24), 'white')
    draw = ImageDraw.Draw(panel)
    for index, (label, picture) in enumerate(panels):
        panel.paste(picture.resize((display_w, display_h), Image.Resampling.NEAREST),
                    (index*display_w, 24))
        draw.text((index*display_w+3, 5), label, fill='black')
    dest = output/'depth_comparison'/relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    panel.save(dest)
