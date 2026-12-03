//
//  MainViewController.swift
//  Freekick
//
//  Setup Instructions screen, shown when the user taps Start in developer mode or
//  from a fresh install with no recordings. Visual language matches the rest of the
//  app: background image + gradient overlay, Inter type, translucent primary button.
//

import UIKit
import AVFoundation

class MainViewController: UIViewController {

    private let gifImageView = UIImageView()
    private let playButton = UIButton(type: .system)

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .black
        // Storyboard scene is intentionally bare (see Main.storyboard), but hide anything
        // that might linger to be safe.
        view.subviews.forEach { $0.isHidden = true }
        setupBackground()
        setupContent()
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        // Setup screen keeps the nav bar visible for the back arrow.
        navigationController?.setNavigationBarHidden(false, animated: animated)
    }

    private func setupBackground() {
        let background = UIImageView(image: UIImage(named: "appbackground"))
        background.translatesAutoresizingMaskIntoConstraints = false
        background.contentMode = .scaleAspectFill
        background.clipsToBounds = true
        view.addSubview(background)

        let overlay = SetupGradientOverlay()
        overlay.translatesAutoresizingMaskIntoConstraints = false
        overlay.topColor = UIColor.black.withAlphaComponent(0.70)
        overlay.bottomColor = UIColor.black.withAlphaComponent(0.55)
        view.addSubview(overlay)

        NSLayoutConstraint.activate([
            background.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            background.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            background.topAnchor.constraint(equalTo: view.topAnchor),
            background.bottomAnchor.constraint(equalTo: view.bottomAnchor),
            overlay.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            overlay.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            overlay.topAnchor.constraint(equalTo: view.topAnchor),
            overlay.bottomAnchor.constraint(equalTo: view.bottomAnchor)
        ])
    }

    private func setupContent() {
        let titleLabel = UILabel()
        titleLabel.translatesAutoresizingMaskIntoConstraints = false
        titleLabel.text = "Setup"
        titleLabel.font = UIFont(name: "Inter-ExtraBold", size: 30) ?? UIFont.systemFont(ofSize: 30, weight: .heavy)
        titleLabel.textColor = .white
        titleLabel.textAlignment = .center
        view.addSubview(titleLabel)

        gifImageView.translatesAutoresizingMaskIntoConstraints = false
        gifImageView.contentMode = .scaleAspectFit
        gifImageView.clipsToBounds = true
        gifImageView.layer.cornerRadius = 12
        gifImageView.backgroundColor = UIColor.white.withAlphaComponent(0.05)
        gifImageView.loadGif(name: "freekickExample")
        view.addSubview(gifImageView)

        let stepsStack = UIStackView()
        stepsStack.translatesAutoresizingMaskIntoConstraints = false
        stepsStack.axis = .vertical
        stepsStack.spacing = 18
        stepsStack.alignment = .fill
        stepsStack.addArrangedSubview(makeStepRow(number: 1, text: "Set your phone on the ground or on a tripod"))
        stepsStack.addArrangedSubview(makeStepRow(number: 2, text: "Position the goal on one side of the screen"))
        stepsStack.addArrangedSubview(makeStepRow(number: 3, text: "Kick from the other side (8 shots max)"))
        view.addSubview(stepsStack)

        let footerLabel = UILabel()
        footerLabel.translatesAutoresizingMaskIntoConstraints = false
        footerLabel.text = "Double tap anywhere to end your session early."
        footerLabel.font = UIFont.italicSystemFont(ofSize: 13)
        footerLabel.textColor = UIColor.white.withAlphaComponent(0.65)
        footerLabel.textAlignment = .center
        footerLabel.numberOfLines = 0
        view.addSubview(footerLabel)

        configurePlayButton()
        view.addSubview(playButton)

        NSLayoutConstraint.activate([
            // Title near the top, below the nav bar.
            titleLabel.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor, constant: 16),
            titleLabel.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 20),
            titleLabel.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -20),

            // GIF directly below the title, 16:9. Width capped so it stays in the top half on
            // any device and leaves enough room below for the steps + button.
            gifImageView.topAnchor.constraint(equalTo: titleLabel.bottomAnchor, constant: 18),
            gifImageView.centerXAnchor.constraint(equalTo: view.centerXAnchor),
            gifImageView.widthAnchor.constraint(equalTo: view.widthAnchor, multiplier: 0.88),
            gifImageView.heightAnchor.constraint(equalTo: gifImageView.widthAnchor, multiplier: 9.0 / 16.0),

            // Steps block sits in the bottom half, with room for the footer + button below.
            stepsStack.topAnchor.constraint(greaterThanOrEqualTo: gifImageView.bottomAnchor, constant: 28),
            stepsStack.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 32),
            stepsStack.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -32),

            // Play button pinned to the bottom safe area.
            playButton.centerXAnchor.constraint(equalTo: view.centerXAnchor),
            playButton.widthAnchor.constraint(equalToConstant: 260),
            playButton.heightAnchor.constraint(equalToConstant: 60),
            playButton.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.bottomAnchor, constant: -24),

            // Footer between the steps and the button.
            footerLabel.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 30),
            footerLabel.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -30),
            footerLabel.bottomAnchor.constraint(equalTo: playButton.topAnchor, constant: -18),

            // The steps' bottom sits above the footer with breathing room. Using >= so the
            // layout stays valid when the GIF pushes the stack down on taller phones.
            stepsStack.bottomAnchor.constraint(lessThanOrEqualTo: footerLabel.topAnchor, constant: -20)
        ])
    }

    private func makeStepRow(number: Int, text: String) -> UIView {
        let container = UIView()
        container.translatesAutoresizingMaskIntoConstraints = false

        let numberLabel = UILabel()
        numberLabel.translatesAutoresizingMaskIntoConstraints = false
        numberLabel.text = "\(number)."
        numberLabel.font = UIFont(name: "Inter-Bold", size: 20) ?? UIFont.systemFont(ofSize: 20, weight: .bold)
        numberLabel.textColor = HowItWorksViewController.accentGreen
        numberLabel.setContentHuggingPriority(.required, for: .horizontal)
        numberLabel.setContentCompressionResistancePriority(.required, for: .horizontal)
        container.addSubview(numberLabel)

        let textLabel = UILabel()
        textLabel.translatesAutoresizingMaskIntoConstraints = false
        textLabel.text = text
        textLabel.font = UIFont(name: "Inter-Regular", size: 16) ?? UIFont.systemFont(ofSize: 16, weight: .regular)
        textLabel.textColor = UIColor.white.withAlphaComponent(0.92)
        textLabel.numberOfLines = 0
        container.addSubview(textLabel)

        NSLayoutConstraint.activate([
            numberLabel.leadingAnchor.constraint(equalTo: container.leadingAnchor),
            numberLabel.topAnchor.constraint(equalTo: container.topAnchor),

            textLabel.leadingAnchor.constraint(equalTo: numberLabel.trailingAnchor, constant: 10),
            textLabel.trailingAnchor.constraint(equalTo: container.trailingAnchor),
            textLabel.topAnchor.constraint(equalTo: container.topAnchor),
            textLabel.bottomAnchor.constraint(equalTo: container.bottomAnchor)
        ])
        return container
    }

    private func configurePlayButton() {
        playButton.translatesAutoresizingMaskIntoConstraints = false
        playButton.setTitle("Play", for: .normal)
        playButton.setTitleColor(.white, for: .normal)
        playButton.titleLabel?.font = UIFont.systemFont(ofSize: 19, weight: .bold)
        playButton.backgroundColor = UIColor.white.withAlphaComponent(0.42)
        playButton.layer.cornerRadius = 30
        playButton.layer.borderColor = UIColor.white.withAlphaComponent(0.20).cgColor
        playButton.layer.borderWidth = 1
        playButton.layer.shadowColor = UIColor.black.cgColor
        playButton.layer.shadowRadius = 10
        playButton.layer.shadowOpacity = 0.25
        playButton.layer.shadowOffset = CGSize(width: 0, height: 4)
        playButton.addTarget(self, action: #selector(playTapped), for: .touchUpInside)
    }

    @objc private func playTapped() {
        guard let sp = storyboard?.instantiateViewController(withIdentifier: "SourcePickerViewController") else { return }
        navigationController?.pushViewController(sp, animated: true)
    }
}

// MARK: - SetupGradientOverlay
// Private gradient overlay view, same pattern as HomeViewController's HowToPlayGradientOverlay.
// Lives here instead of being shared so each screen can tune its own gradient independently.
private class SetupGradientOverlay: UIView {
    var topColor: UIColor = .clear { didSet { updateColors() } }
    var bottomColor: UIColor = .clear { didSet { updateColors() } }

    override class var layerClass: AnyClass { CAGradientLayer.self }
    private var gradientLayer: CAGradientLayer { layer as! CAGradientLayer }

    override init(frame: CGRect) {
        super.init(frame: frame)
        gradientLayer.startPoint = CGPoint(x: 0.5, y: 0)
        gradientLayer.endPoint = CGPoint(x: 0.5, y: 1)
        isUserInteractionEnabled = false
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not implemented") }

    private func updateColors() {
        gradientLayer.colors = [topColor.cgColor, bottomColor.cgColor]
    }
}
