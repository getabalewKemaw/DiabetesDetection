import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Diabetes prediction project")
    parser.add_argument("command", choices=["train", "app"], help="Command to run")
    args = parser.parse_args()

    if args.command == "train":
        from src.training.train_all import train_all

        train_all()
    else:
        from app.gradio_app import demo

        demo.launch()


if __name__ == "__main__":
    main()
