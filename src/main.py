"""IntentForge CLI."""
import click

@click.group()
def cli():
    """IntentForge — Conversational Intent Classification"""
    pass

@cli.command()
@click.argument("text")
def classify(text):
    """Classify intent of a user utterance."""
    from .classification.intent_classifier import HierarchicalIntentClassifier, OutOfDomainDetector
    classifier = HierarchicalIntentClassifier()
    result = classifier.classify(text)
    ood = OutOfDomainDetector()
    click.echo(f"\n🎯 Intent Classification")
    click.echo(f"{'='*50}")
    click.echo(f"Text: {text}")
    click.echo(f"Domain: {result.domain}")
    click.echo(f"Intent: {result.intent}")
    click.echo(f"Confidence: {result.confidence:.0%}")
    if result.slots:
        click.echo(f"\n📋 Extracted Slots:")
        for slot, value in result.slots.items():
            click.echo(f"  • {slot}: {value}")
    if ood.is_ood(result):
        click.echo(f"\n⚠️ Out-of-domain: {ood.get_suggestion(text)}")

if __name__ == "__main__":
    cli()
