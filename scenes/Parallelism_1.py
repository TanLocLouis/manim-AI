from manim import *


class TransformerBlock(VGroup):
    def __init__(self, label="Transformer\nBlock", color=BLUE_E, **kwargs):
        super().__init__(**kwargs)
        self.rect = RoundedRectangle(
            width=2,
            height=0.7,
            corner_radius=0.08,
            stroke_color=BLUE_A,
            stroke_width=2,
            fill_color=color,
            fill_opacity=0.9,
        )
        self.label = Text(label, font_size=20, color=WHITE, line_spacing=0.8).move_to(self.rect)
        self.add(self.rect, self.label)


class OtherBlock(VGroup):
    def __init__(self, label="Other", color=RED_E, width=0.92, font_size=12, **kwargs):
        super().__init__(**kwargs)
        self.rect = RoundedRectangle(
            width=width,
            height=0.78,
            corner_radius=0.08,
            stroke_color=RED_A,
            stroke_width=2,
            fill_color=color,
            fill_opacity=0.95,
        )
        self.label = Text(label, font_size=font_size, color=WHITE).move_to(self.rect)
        self.add(self.rect, self.label)

class CPU(VGroup):
    def __init__(
        self,
        color=BLUE,
        label_color=BLUE,
        body_size=2.2,
        pin_size=0.16,
        pin_gap=0.06,
        label_font_size=34,
        **kwargs,
    ):
        super().__init__(**kwargs)

        label = Text("CPU", font_size=label_font_size, color=label_color)

        body = RoundedRectangle(
            width=body_size,
            height=body_size,
            corner_radius=0.12,
            stroke_color=color,
            stroke_width=4,
            fill_color=color,
            fill_opacity=0.08,
        )

        die = RoundedRectangle(
            width=body_size * 0.58,
            height=body_size * 0.58,
            corner_radius=0.08,
            stroke_width=0,
            fill_color=color,
            fill_opacity=1,
        )

        pin_offsets = [-0.55, 0.0, 0.55]
        pins = VGroup()
        half = body_size / 2
        for offset in pin_offsets:
            pins.add(
                Rectangle(
                    width=pin_size,
                    height=pin_size * 0.55,
                    stroke_width=0,
                    fill_color=color,
                    fill_opacity=1,
                ).move_to([offset, half + pin_size * 0.35 + pin_gap, 0])
            )
            pins.add(
                Rectangle(
                    width=pin_size,
                    height=pin_size * 0.55,
                    stroke_width=0,
                    fill_color=color,
                    fill_opacity=1,
                ).move_to([offset, -(half + pin_size * 0.35 + pin_gap), 0])
            )
            pins.add(
                Rectangle(
                    width=pin_size * 0.55,
                    height=pin_size,
                    stroke_width=0,
                    fill_color=color,
                    fill_opacity=1,
                ).move_to([half + pin_size * 0.35 + pin_gap, offset, 0])
            )
            pins.add(
                Rectangle(
                    width=pin_size * 0.55,
                    height=pin_size,
                    stroke_width=0,
                    fill_color=color,
                    fill_opacity=1,
                ).move_to([-(half + pin_size * 0.35 + pin_gap), offset, 0])
            )

        icon = VGroup(body, die, pins)
        self.add(label, icon)
        self.arrange(DOWN, buff=0.22)

class GPUFrame(VGroup):
    def __init__(self, label, width=14.0, height=0.95, **kwargs):
        super().__init__(**kwargs)
        self.frame = RoundedRectangle(
            width=width,
            height=height,
            corner_radius=0.03,
            stroke_color=GREY_B,
            stroke_width=2,
            fill_color=BLACK,
            fill_opacity=0.35,
        )
        self.label = Text(label, font_size=20, color=GREEN).rotate(PI / 2).next_to(self.frame, LEFT, buff=0.35)
        self.add(self.frame, self.label)


class VideoIntro(Scene):
    def construct(self):
        # Title
        title = Text("Pipeline Parallelism", font_size=42, color=YELLOW).to_edge(UP)
        self.play(Write(title), run_time=3)

        self.wait(1)

        # CPU Frame
        cpu0 = CPU().next_to(title, DOWN, buff=0.35).scale(0.8)
        self.play(Create(cpu0, run_time=3))

        self.wait(1)

        # GPU Frame
        gpu0 = GPUFrame("GPU0").next_to(cpu0, DOWN, buff=0.35).scale(0.9)
        gpu1 = GPUFrame("GPU1").next_to(gpu0, DOWN, buff=0.35).scale(0.9)
        self.play(Create(gpu0), Create(gpu1), run_time=1)

        self.wait(1)

        other_block = OtherBlock(label="Embedding", width=1.0, font_size=12).scale(1.0)
        transformer_blocks = VGroup(*[TransformerBlock().scale(1.0) for _ in range(4)])
        trailing_blocks = VGroup(
            OtherBlock(label="RMS Norm", width=1.15, font_size=11),
            OtherBlock(label="Linear", width=0.95, font_size=12),
            OtherBlock(label="Softmax", width=1.0, font_size=11),
        ).scale(1.0)

        top_row = VGroup(other_block, *transformer_blocks, *trailing_blocks).arrange(RIGHT, buff=0.1)
        top_row.move_to(gpu0.frame.get_center())
        top_row.shift(RIGHT * 0.35)
        self.play(LaggedStart(*[FadeIn(block, shift=UP * 0.15) for block in top_row], lag_ratio=0.12), run_time=3)

        bottom_row = VGroup(transformer_blocks[2], transformer_blocks[3], *trailing_blocks).copy().arrange(RIGHT, buff=0.1)
        bottom_row.move_to(gpu1.frame.get_center())
        bottom_row.shift(RIGHT * 1.55)

        # Split blocks in 1 GPU to 2 GPUs and draw a line to indicate the split
        split_x = (transformer_blocks[1].get_right()[0] + transformer_blocks[2].get_left()[0]) / 2
        split_line = Line(
            [split_x, gpu0.frame.get_bottom()[1], 0],
            [split_x, gpu1.frame.get_top()[1], 0],
            color=WHITE,
            stroke_width=1.5,
        )

        self.play(
            transformer_blocks[2].animate.move_to(bottom_row[0]),
            transformer_blocks[3].animate.move_to(bottom_row[1]),
            trailing_blocks[0].animate.move_to(bottom_row[2]),
            trailing_blocks[1].animate.move_to(bottom_row[3]),
            trailing_blocks[2].animate.move_to(bottom_row[4]),
            Create(split_line),
            run_time=1,
        )

        # Simulate data flow through the pipeline 3 times
        for _ in range(3):
            data_chunk = RoundedRectangle(
                width=0.24,
                height=0.24,
                corner_radius=0.04,
                stroke_width=0,
                fill_color=RED,
                fill_opacity=1,
            ).move_to(cpu0)

            self.play(FadeIn(data_chunk, scale=1.2))

            post_split_path = [
                other_block,
                transformer_blocks[0],
                transformer_blocks[1],
                transformer_blocks[2],
                transformer_blocks[3],
                trailing_blocks[0],
                trailing_blocks[1],
                trailing_blocks[2],
            ]
            for block in post_split_path:
                self.play(
                    data_chunk.animate.move_to(block.get_center()),
                    Indicate(block, scale_factor=1.05, color=YELLOW),
                    run_time=0.8,
                )

            self.play(data_chunk.animate.move_to(cpu0.get_center()), run_time=1.2)

        self.wait(3)

