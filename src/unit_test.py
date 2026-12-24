"""
SynQ: Accurate Zero-shot Quantization by Synthesis-aware Fine-tuning (ICLR 2025)

Authors:
- Minjun Kim (minjun.kim@snu.ac.kr), Seoul National University
- Jongjin Kim (j2kim99@snu.ac.kr), Seoul National University
- U Kang (ukang@snu.ac.kr), Seoul National University

Version : 1.1

Date : Feb. 7th, 2025

Main Contact: Minjun Kim

This software is free of charge under research purposes.

For other purposes (e.g. commercial), please contact the authors.

distill_data.py
    - codes for generating distilled data

This code is mainly based on
    - ZeroQ: https://github.com/amirgholami/ZeroQ
    - HAST: https://github.com/lihuantong/HAST
"""
import math
import os
import sys
import unittest

import torch
from torch import nn

from main_direct import Generator
from logit_alignment import ScaledLogitAlignment

sys.path.append(os.path.join(os.path.dirname(__file__), 'data_generate'))
from distill_data import check_path, entropy_loss, LabelSmoothing, OutputHook, DistillData

class DummyOption:
    """
    Dummy class for testing Generator object.
    """
    def __init__(self):
        self.num_classes = 10
        self.latent_dim = 100
        self.img_size = 32
        self.channels = 3


class TestDistillData(unittest.TestCase):
    """
    Test cases for unit testing the distill_data.py module.
    """
    def setUp(self):
        class Args:
            """
            Arguments for unit-testing.
            """
            model = 'resnet18'
            save_path_head = './test_dir'
            batch_size = 4
            num_data = 1280
            lbns = False
            calib_centers = None

        self.args = Args()

        if not os.path.exists(self.args.save_path_head):
            os.makedirs(self.args.save_path_head)

        self.teacher_model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2, stride=2),
            torch.nn.Flatten(),
            torch.nn.Linear(64 * 16 * 16, 1024),
            torch.nn.ReLU(),
            torch.nn.Linear(1024, 10)
        ).cuda()

    def tearDown(self):
        if os.path.exists(self.args.save_path_head):
            import shutil
            shutil.rmtree(self.args.save_path_head)

    def test_check_path(self):
        """Test if check_path correctly creates directories."""
        test_path = './test_dir/test_file.pickle'
        check_path(test_path)
        self.assertTrue(os.path.exists(os.path.dirname(test_path)))
        os.rmdir(os.path.dirname(test_path))

    def test_label_smoothing(self):
        """Test LabelSmoothing forward pass."""
        criterion = LabelSmoothing(smoothing=0.1)
        inputs = torch.randn(5, 10).cuda()
        targets = torch.randint(0, 10, (5,)).cuda()
        loss = criterion(inputs, targets)
        self.assertTrue(isinstance(loss.item(), float))

    def test_output_hook(self):
        """Test OutputHook functionality."""
        model = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1).cuda()
        hook = OutputHook()
        model.register_forward_hook(hook.hook)
        input_tensor = torch.randn(1, 3, 32, 32).cuda()
        model(input_tensor)
        self.assertIsNotNone(hook.outputs)

    def test_hook_fn_forward(self):
        """Test DistillData's hook_fn_forward function for BatchNorm2d."""
        distill_data = DistillData(self.args)
        model = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        ).cuda()

        input_tensor = torch.randn(1, 3, 32, 32).cuda()
        for _, m in model.named_modules():
            if isinstance(m, nn.BatchNorm2d):
                m.register_forward_hook(distill_data.hook_fn_forward)

        # Forward pass to trigger the hook
        model(input_tensor)

        # Check that mean and var have been captured
        self.assertTrue(len(distill_data.mean_list) > 0)
        self.assertTrue(len(distill_data.var_list) > 0)
        self.assertEqual(distill_data.mean_list[0].shape, torch.Size([64]))
        self.assertEqual(distill_data.var_list[0].shape, torch.Size([64]))

    def test_output_hook_clear(self):
        """
        Tests if the 'clear' method of 'OutputHook' correctly sets' outputs' to None.
        """
        hook = OutputHook()
        hook.outputs = torch.tensor([1, 2, 3])
        hook.clear()
        self.assertIsNone(hook.outputs)

    # 추가된 Generator 관련 테스트
    def test_generator_creation(self):
        """Test Generator object creation."""
        options = DummyOption()
        generator = Generator(options=options)
        self.assertIsInstance(generator, Generator)

    def test_generator_forward_output_size(self):
        """Test the output size of the Generator's forward pass."""
        options = DummyOption()
        generator = Generator(options=options)
        z = torch.randn(1, options.latent_dim)
        labels = torch.randint(0, options.num_classes, (1,))
        output = generator(z, labels)
        self.assertEqual(output.shape, (1, options.channels, options.img_size, options.img_size))

    def test_generator_label_embedding(self):
        """Test the label embedding in the Generator."""
        options = DummyOption()
        generator = Generator(options=options)
        labels = torch.randint(0, options.num_classes, (1,))
        embedded_labels = generator.label_emb(labels)
        self.assertEqual(embedded_labels.shape, (1, options.latent_dim))

    def test_generator_intermediate_output_size(self):
        """Test intermediate output size in Generator's forward pass."""
        options = DummyOption()
        generator = Generator(options=options)
        z = torch.randn(1, options.latent_dim)
        labels = torch.randint(0, options.num_classes, (1,))
        out = generator.l1(torch.mul(generator.label_emb(labels), z))
        self.assertEqual(
            out.view(1, 128, options.img_size // 4, options.img_size // 4).shape,
            (1, 128, 8, 8)
            )

    def test_generator_no_nan_in_output(self):
        """Test that the Generator output does not contain NaN values."""
        options = DummyOption()
        generator = Generator(options=options)
        z = torch.randn(1, options.latent_dim)
        labels = torch.randint(0, options.num_classes, (1,))
        output = generator(z, labels)
        self.assertFalse(torch.isnan(output).any())

    def test_entropy_loss(self):
        """Entropy is log(C) for uniform and near zero for confident predictions."""
        uniform = entropy_loss(torch.zeros(4, 10))
        self.assertAlmostEqual(uniform.item(), math.log(10), places=5)
        confident = entropy_loss(1000.0 * torch.eye(10))
        self.assertAlmostEqual(confident.item(), 0.0, places=5)

    def test_entropy_loss_descent_raises_confidence(self):
        """A gradient step on the entropy increases the top-1 probability."""
        logits = torch.tensor([[2.0, 1.0, 0.0]], requires_grad=True)
        entropy_loss(logits).backward()
        updated = logits.detach() - logits.grad
        self.assertGreater(updated.softmax(1).max().item(), logits.softmax(1).max().item())

    def test_logit_alignment_zero_for_equal_logits(self):
        """Identical logits have no alignment error."""
        logits = torch.randn(2, 10)
        self.assertEqual(ScaledLogitAlignment(16)(logits, logits.clone()).item(), 0.0)

    def test_logit_alignment_detects_shift(self):
        """A constant shift, invisible to softmax, yields a positive loss."""
        logits = torch.tensor([[2.0, 4.0, 6.0]])
        self.assertTrue(torch.allclose(logits.softmax(1), (logits + 10).softmax(1)))
        self.assertGreater(ScaledLogitAlignment(16)(logits, logits + 10).item(), 0.0)

    def test_logit_alignment_is_squared_norm(self):
        """The loss sums squared differences per sample and averages over the batch."""
        module = ScaledLogitAlignment(16)
        student, teacher = torch.randn(3, 10), torch.randn(3, 10)
        diff = module.attend(student) - module.attend(teacher)
        expected = diff.pow(2).flatten(1).sum(1).mean()
        self.assertAlmostEqual(module(student, teacher).item(), expected.item(), places=4)

    def test_logit_alignment_gradients(self):
        """The student and the adapter receive gradients, the teacher does not."""
        module = ScaledLogitAlignment(16)
        student = torch.randn(2, 10, requires_grad=True)
        teacher = torch.randn(2, 10, requires_grad=True)
        module(student, teacher).backward()
        self.assertGreater(student.grad.abs().sum().item(), 0.0)
        self.assertIsNone(teacher.grad)
        self.assertTrue(all(p.grad is not None for p in module.parameters()))


if __name__ == '__main__':
    unittest.main()
