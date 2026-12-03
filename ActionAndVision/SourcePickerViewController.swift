/*
See LICENSE folder for this sample’s licensing information.

Abstract:
Lets the user choose a video source — Live Camera or Upload Video.
*/

import UIKit
import AVFoundation
import PhotosUI

class SourcePickerViewController: UIViewController {

    private let gameManager = GameManager.shared

    override func viewDidLoad() {
        super.viewDidLoad()
        gameManager.stateMachine.enter(GameManager.InactiveState.self)
        view.backgroundColor = .black
        setupBackground()
        setupContent()
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        navigationController?.setNavigationBarHidden(false, animated: animated)
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        // Auto-forward when EITHER:
        //   - recordedVideoSource is set (Recordings flow, or upload)
        //   - directToLiveCamera is set (non-dev Start Session flow — see HomeViewController.playTapped)
        // Consume directToLiveCamera on the way through so it can't linger and mis-fire next time.
        let shouldForwardToLive = gameManager.directToLiveCamera
        if gameManager.recordedVideoSource != nil || shouldForwardToLive {
            if shouldForwardToLive { gameManager.directToLiveCamera = false }
            performSegue(withIdentifier: "ShowRootControllerSegue", sender: self)
            return
        }
        // Manual state (initial dev-mode landing, or a gameplay-cancel return trip):
        //   - Non-dev: auto-pop to Home. This is the second half of the two-step return from
        //     gameplay — RootVC pops to here (landscape → landscape, no rotation), and this
        //     pop takes us the rest of the way to Home where portrait rotation happens on a
        //     simpler screen than the live-camera view.
        //   - Dev mode: stay put so the developer can pick a different source. Strip Setup
        //     Instructions (MainViewController) from the back stack so long-pressing back
        //     from here only shows Home instead of both Home and Setup Instructions.
        if !SettingsStore.shared.developerMode {
            navigationController?.popToRootViewController(animated: true)
        } else if let nav = navigationController {
            let stack = nav.viewControllers
            let filtered = stack.filter { !($0 is MainViewController) }
            if filtered.count != stack.count {
                nav.setViewControllers(filtered, animated: false)
            }
        }
    }

    private func setupBackground() {
        let background = UIImageView(image: UIImage(named: "appbackground"))
        background.translatesAutoresizingMaskIntoConstraints = false
        background.contentMode = .scaleAspectFill
        background.clipsToBounds = true
        view.addSubview(background)

        let overlay = SourcePickerGradientOverlay()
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
        titleLabel.text = "Video Source"
        titleLabel.font = UIFont(name: "Inter-ExtraBold", size: 28) ?? UIFont.systemFont(ofSize: 28, weight: .heavy)
        titleLabel.textColor = .white
        titleLabel.textAlignment = .center
        view.addSubview(titleLabel)

        let subtitleLabel = UILabel()
        subtitleLabel.translatesAutoresizingMaskIntoConstraints = false
        subtitleLabel.text = "Record a new session or analyze footage you already have."
        subtitleLabel.font = UIFont.systemFont(ofSize: 15, weight: .regular)
        subtitleLabel.textColor = UIColor.white.withAlphaComponent(0.75)
        subtitleLabel.textAlignment = .center
        subtitleLabel.numberOfLines = 0
        view.addSubview(subtitleLabel)

        let liveTile = SourceTile(systemImage: "video", title: "Live Camera")
        liveTile.actionHandler = { [weak self] in self?.liveCameraSelected() }

        let uploadTile = SourceTile(systemImage: "square.and.arrow.up", title: "Upload Video")
        uploadTile.actionHandler = { [weak self] in self?.uploadVideoSelected() }

        let tilesStack = UIStackView(arrangedSubviews: [liveTile, uploadTile])
        tilesStack.translatesAutoresizingMaskIntoConstraints = false
        tilesStack.axis = .vertical
        tilesStack.spacing = 16
        tilesStack.distribution = .fillEqually
        view.addSubview(tilesStack)

        NSLayoutConstraint.activate([
            titleLabel.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor, constant: 16),
            titleLabel.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 20),
            titleLabel.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -20),

            subtitleLabel.topAnchor.constraint(equalTo: titleLabel.bottomAnchor, constant: 8),
            subtitleLabel.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 32),
            subtitleLabel.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -32),

            // Two tiles stacked vertically, centered. Fixed tile height keeps the icons/labels
            // at a consistent size whatever the screen height; fillEqually distribution means
            // the stack sizes from the tile height, not the ambient layout.
            tilesStack.centerYAnchor.constraint(equalTo: view.safeAreaLayoutGuide.centerYAnchor, constant: 20),
            tilesStack.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 36),
            tilesStack.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -36),
            liveTile.heightAnchor.constraint(equalToConstant: 130)
        ])
    }

    @objc private func liveCameraSelected() {
        performSegue(withIdentifier: "ShowRootControllerSegue", sender: self)
    }

    @objc private func uploadVideoSelected() {
        handleUploadVideoButton(self)
    }

    @IBAction func handleUploadVideoButton(_ sender: Any) {
        let docPicker = UIDocumentPickerViewController(forOpeningContentTypes: [.movie], asCopy: true)
        docPicker.delegate = self
        present(docPicker, animated: true)
    }

    // Unwind target for the close button on RootViewController. Still wired through the
    // storyboard (the close button's unwind segue looks up any VC in the back stack that
    // implements this selector), so it has to stay an @IBAction.
    @IBAction func revertToSourcePicker(_ segue: UIStoryboardSegue) {
        gameManager.reset()
    }
}

extension SourcePickerViewController: UIDocumentPickerDelegate {
    func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) {
        gameManager.recordedVideoSource = nil
    }

    func documentPicker(_ controller: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) {
        guard let url = urls.first else { return }
        gameManager.recordedVideoSource = AVAsset(url: url)
        performSegue(withIdentifier: "ShowRootControllerSegue", sender: self)
    }

    override var supportedInterfaceOrientations: UIInterfaceOrientationMask {
        return .landscape
    }

    override var preferredInterfaceOrientationForPresentation: UIInterfaceOrientation {
        return .landscapeRight
    }
}

// MARK: - SourceTile
// Tap-to-pick tile with a system icon, a title, and a subtle press animation. Styled to
// match the rest of the app (translucent white fill, Inter-Bold title).
private class SourceTile: UIView {
    var actionHandler: (() -> Void)?

    init(systemImage: String, title: String) {
        super.init(frame: .zero)
        translatesAutoresizingMaskIntoConstraints = false
        backgroundColor = UIColor.white.withAlphaComponent(0.10)
        layer.cornerRadius = 14
        layer.borderColor = UIColor.white.withAlphaComponent(0.18).cgColor
        layer.borderWidth = 1

        let iconView = UIImageView()
        iconView.translatesAutoresizingMaskIntoConstraints = false
        iconView.image = UIImage(systemName: systemImage)
        iconView.tintColor = .white
        iconView.contentMode = .scaleAspectFit
        iconView.preferredSymbolConfiguration = UIImage.SymbolConfiguration(pointSize: 34, weight: .regular)
        addSubview(iconView)

        let titleLabel = UILabel()
        titleLabel.translatesAutoresizingMaskIntoConstraints = false
        titleLabel.text = title
        titleLabel.font = UIFont(name: "Inter-Bold", size: 17) ?? UIFont.systemFont(ofSize: 17, weight: .semibold)
        titleLabel.textColor = .white
        titleLabel.textAlignment = .center
        addSubview(titleLabel)

        NSLayoutConstraint.activate([
            iconView.centerXAnchor.constraint(equalTo: centerXAnchor),
            iconView.centerYAnchor.constraint(equalTo: centerYAnchor, constant: -10),
            iconView.widthAnchor.constraint(equalToConstant: 44),
            iconView.heightAnchor.constraint(equalToConstant: 44),

            titleLabel.topAnchor.constraint(equalTo: iconView.bottomAnchor, constant: 8),
            titleLabel.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 12),
            titleLabel.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12)
        ])

        isUserInteractionEnabled = true
        let tap = UITapGestureRecognizer(target: self, action: #selector(tapped))
        addGestureRecognizer(tap)
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) not implemented") }

    @objc private func tapped() {
        // Brief press animation so tapping the tile feels responsive.
        UIView.animate(withDuration: 0.08, animations: {
            self.transform = CGAffineTransform(scaleX: 0.97, y: 0.97)
        }, completion: { _ in
            UIView.animate(withDuration: 0.12) {
                self.transform = .identity
            }
        })
        actionHandler?()
    }
}

// MARK: - SourcePickerGradientOverlay
// Private gradient overlay view, same pattern as the other screens.
private class SourcePickerGradientOverlay: UIView {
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
