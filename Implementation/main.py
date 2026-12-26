"""Command line: python main.py <command>"""

import argparse

import config
from dataset import TARGETS, load_split
from descriptives import write_descriptives
from embeddings import embed, embed_column, embed_target
from enrichment import save_glosses, write_glosses
from experiment import run_target
from interpretation import assess_themes, name_clusters
from llm import LanguageModel
from model import AspectStance
from prompting import run_few_shot, run_zero_shot
from report import write_report

TARGET_BY_KEY = {target.key: target for target in TARGETS}


def main():
    args = parse_arguments()
    if args.command == "report":
        write_report()
    elif args.command == "describe":
        write_descriptives()
    elif args.command == "predict":
        predict(TARGET_BY_KEY[args.target], args.posts, args.lite)
    else:
        for key in args.target:
            run_command(args, TARGET_BY_KEY[key])


def run_command(args, target):
    match args.command:
        case "glosses":
            save_glosses(target, LanguageModel())
        case "embed":
            embed_target(target)
        case "run":
            run_target(target, args.seeds)
        case "zero-shot":
            run_zero_shot(target, LanguageModel())
        case "few-shot":
            run_few_shot(target, LanguageModel())
        case "name-clusters":
            name_clusters(target, LanguageModel())
        case "assess-themes":
            assess_themes(target, LanguageModel(config.THEME_MODEL, config.THEME_GENERATION))


def predict(target, posts, lite):
    train = load_split(target, "Train")
    train_glosses = new_glosses = None
    if not lite:
        train_glosses = embed_column(target, "Train", train, "Gloss")
        new_glosses = embed(write_glosses(target, posts, LanguageModel()), "new_glosses")

    train_posts = embed_column(target, "Train", train, "Post")
    model = AspectStance().fit(train_posts, train["Stance"], train_glosses)
    stances, clusters = model.predict(embed(posts, "new_posts"), new_glosses)
    for number, (stance, cluster) in enumerate(zip(stances, clusters), start=1):
        print(f"Post {number}: {stance}, cluster {cluster} of {len(model.clusters.centers)}")


def parse_arguments():
    parser = argparse.ArgumentParser(description="AspectStance: experiments and predictions")
    commands = parser.add_subparsers(dest="command", required=True)
    keys = list(TARGET_BY_KEY)

    descriptions = {
        "glosses": "write the glosses that are missing from GLOSS_DIR",
        "embed": "extract the embeddings of all posts and glosses",
        "run": "fit and evaluate the ensembles, the random centers, and logistic regression",
        "zero-shot": "run the zero-shot prompting baseline",
        "few-shot": "run the few-shot prompting baseline",
        "name-clusters": "name the clusters in ASPECT_DIR",
        "assess-themes": "assess the common theme of the clusters in ASPECT_DIR",
    }
    for name, description in descriptions.items():
        command = commands.add_parser(name, help=description)
        command.add_argument("--target", nargs="+", choices=keys, default=keys, metavar="TARGET")
        if name == "run":
            command.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)

    commands.add_parser("report", help="write the tables of the paper from the saved results")
    commands.add_parser("describe", help="describe the training glosses and the clusters in ASPECT_DIR")

    command = commands.add_parser("predict", help="predict the stance and cluster of new posts")
    command.add_argument("target", choices=keys, metavar="TARGET")
    command.add_argument("posts", nargs="+")
    command.add_argument("--lite", action="store_true", help="use the posts without glosses")
    return parser.parse_args()


if __name__ == "__main__":
    main()
